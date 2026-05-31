import os
import time
import math
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter
from quanser.hardware import HIL, HILError


# ============================================================
# Utilities
# ============================================================

def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def moving_average(values, window=10):
    if len(values) == 0:
        return np.array([], dtype=np.float32)
    if len(values) < window:
        return np.array(values, dtype=np.float32)
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(values, kernel, mode="valid")


# ============================================================
# Environment
# ============================================================

class QubeServo3Env:
    """
    Real-hardware QUBE Servo 3 environment.

    Preserved constraints:
    - real hardware HIL access
    - explicit reset() routine with human intervention when needed
    - direct motor-voltage action
    - angle calibration and sanity checks

    Main redesign points:
    - periodic observation [sin(theta), cos(theta), sin(alpha), cos(alpha), theta_dot_f, alpha_dot_f]
    - reset acceptance based on multi-sample quiet-state measurement
    - hardware-safe bottom-only resets for training and evaluation
    - swing-up reward for bottom -> swing-up -> near-upright hold
    - deterministic evaluation always from bottom-like starts
    """

    def __init__(
        self,
        card_identifier="0",
        dt=0.01,
        max_voltage=2.3,
        max_steps=700,
        theta_limit=3.0,
        theta_dot_limit=80.0,
        alpha_dot_limit=120.0,
        theta_counts_per_rev=2048,
        alpha_counts_per_rev=2048,
        theta_offset_counts=0,
        alpha_down_offset_counts=0,
        velocity_filter_beta=0.25,
        reset_sample_count=6,
        reset_sample_dt=0.03,
        reset_max_tries=10,
        reset_accept_midangle_after=4,
        reset_nudge_after=7,
        reset_nudge_voltage=0.8,
        reset_nudge_time=0.10,
    ):
        self.dt = float(dt)
        self.max_voltage = float(max_voltage)
        self.max_steps = int(max_steps)
        self.theta_limit = float(theta_limit)
        self.theta_dot_limit = float(theta_dot_limit)
        self.alpha_dot_limit = float(alpha_dot_limit)

        self.theta_counts_per_rev = int(theta_counts_per_rev)
        self.alpha_counts_per_rev = int(alpha_counts_per_rev)
        self.theta_offset_counts = int(theta_offset_counts)
        self.alpha_down_offset_counts = int(alpha_down_offset_counts)

        self.velocity_filter_beta = float(velocity_filter_beta)
        self.reset_sample_count = int(reset_sample_count)
        self.reset_sample_dt = float(reset_sample_dt)
        self.reset_max_tries = int(reset_max_tries)
        self.reset_accept_midangle_after = int(reset_accept_midangle_after)
        self.reset_nudge_after = int(reset_nudge_after)
        self.reset_nudge_voltage = float(reset_nudge_voltage)
        self.reset_nudge_time = float(reset_nudge_time)

        self.state_dim = 6
        self.action_dim = 1

        self.analog_output_channels = np.array([0], dtype=np.uint32)
        self.digital_output_channels = np.array([0], dtype=np.uint32)
        self.encoder_channels = np.array([0, 1], dtype=np.uint32)

        self.analog_output_buffer = np.zeros(1, dtype=np.float64)
        self.digital_output_buffer = np.array([1], dtype=np.bool_)
        self.encoder_buffer = np.zeros(2, dtype=np.int32)

        self.prev_theta = None
        self.prev_alpha = None
        self.prev_time = None
        self.theta_dot_f = 0.0
        self.alpha_dot_f = 0.0

        self.card = None
        self.card_identifier = str(card_identifier)
        self.state_raw = None
        self.state_obs = None
        self.step_count = 0
        self.bottom_dwell_count = 0
        self.last_reset_mode = None
        self.last_reset_measurement = None

        self.bottom_dwell_count = 0
        self.bottom_dwell_limit = max(1, int(round(1.5 / self.dt)))

        self.open_card()

    # -------------------- hardware lifecycle --------------------

    def open_card(self):
        try:
            self.card = HIL("qube_servo3_usb", self.card_identifier)
        except HILError as e:
            print("Failed to open QUBE-Servo 3")
            print("Error code:", e.errorcode)
            print("Error message:", e.get_error_message())
            self.card = None
            raise

        try:
            self.digital_output_buffer[:] = True
            self.card.write_digital(
                self.digital_output_channels,
                len(self.digital_output_channels),
                self.digital_output_buffer,
            )
        except HILError as e:
            print("Failed to enable amplifier")
            print("Error code:", e.errorcode)
            print("Error message:", e.get_error_message())
            self.close()
            raise

    def is_card_ready(self):
        return self.card is not None and self.card.is_valid()

    def stop(self):
        if self.card is None:
            return
        try:
            self.analog_output_buffer[0] = 0.0
            self.card.write_analog(
                self.analog_output_channels,
                len(self.analog_output_channels),
                self.analog_output_buffer,
            )
        except Exception:
            pass

    def disable_amplifier(self):
        if self.card is None:
            return
        try:
            self.digital_output_buffer[:] = False
            self.card.write_digital(
                self.digital_output_channels,
                len(self.digital_output_channels),
                self.digital_output_buffer,
            )
        except Exception:
            pass

    def clear_watchdog_if_needed(self):
        try:
            if self.card is not None and self.card.is_valid() and hasattr(self.card, "watchdog_clear"):
                self.card.watchdog_clear()
        except Exception:
            pass

    def close(self):
        try:
            self.stop()
            self.disable_amplifier()
            self.clear_watchdog_if_needed()
        finally:
            if self.card is not None:
                try:
                    self.card.close()
                except Exception:
                    pass
                self.card = None

    # -------------------- angle helpers --------------------

    @staticmethod
    def wrap_to_pi(angle):
        return (angle + np.pi) % (2.0 * np.pi) - np.pi

    def counts_to_angle(self, raw_counts, offset_counts, counts_per_rev):
        angle = (raw_counts - offset_counts) * (2.0 * np.pi / counts_per_rev)
        return self.wrap_to_pi(angle)

    def alpha_upright_error(self, alpha):
        return self.wrap_to_pi(alpha - np.pi)

    def classify_init_mode(self, alpha):
        alpha_down = abs(self.wrap_to_pi(alpha))
        alpha_upright = abs(self.alpha_upright_error(alpha))
        if alpha_upright <= np.deg2rad(35.0):
            return "nearupright"
        if alpha_down <= np.deg2rad(35.0):
            return "neardown"
        return "midangle"

    def reset_instruction(self, desired_mode):
        if desired_mode == "neardown":
            return (
                "Place the pendulum DOWN and keep the arm reasonably centered, then let the rig settle."
            )
        if desired_mode == "midangle":
            return (
                "Place the pendulum at an intermediate angle (roughly between down and upright), arm near center, then let it settle."
            )
        if desired_mode == "nearupright":
            return (
                "Place the pendulum near UPRIGHT without balancing it, arm near center, then let it settle."
            )
        return "Place the pendulum in the requested start pose and let the rig settle."

    # -------------------- raw / filtered state --------------------

    def _reset_state_history(self):
        self.prev_theta = None
        self.prev_alpha = None
        self.prev_time = None
        self.theta_dot_f = 0.0
        self.alpha_dot_f = 0.0

    def read_hardware(self):
        if not self.is_card_ready():
            raise RuntimeError("QUBE card is not open or valid")
        try:
            self.card.read_encoder(
                self.encoder_channels,
                len(self.encoder_channels),
                self.encoder_buffer,
            )
        except HILError as e:
            print("Failed to read encoders")
            print("Error code:", e.errorcode)
            print("Error message:", e.get_error_message())
            raise
        return int(self.encoder_buffer[0]), int(self.encoder_buffer[1])

    def read_raw_counts(self):
        return self.read_hardware()

    def _estimate_velocity(self, current_angle, previous_angle, dt_meas):
        if previous_angle is None or dt_meas <= 0.0:
            return 0.0
        delta = self.wrap_to_pi(current_angle - previous_angle)
        return delta / dt_meas

    def _raw_to_observation(self, raw_state):
        theta, alpha, theta_dot, alpha_dot = raw_state
        return np.array(
            [
                np.sin(theta),
                np.cos(theta),
                np.sin(alpha),
                np.cos(alpha),
                theta_dot,
                alpha_dot,
            ],
            dtype=np.float32,
        )

    def read_state(self):
        now = time.time()
        theta_raw, alpha_raw = self.read_hardware()

        theta = self.counts_to_angle(theta_raw, self.theta_offset_counts, self.theta_counts_per_rev)
        alpha = self.counts_to_angle(alpha_raw, self.alpha_down_offset_counts, self.alpha_counts_per_rev)

        dt_meas = self.dt if self.prev_time is None else max(now - self.prev_time, 1e-6)
        theta_dot = self._estimate_velocity(theta, self.prev_theta, dt_meas)
        alpha_dot = self._estimate_velocity(alpha, self.prev_alpha, dt_meas)

        if self.prev_time is None:
            self.theta_dot_f = 0.0
            self.alpha_dot_f = 0.0
        else:
            b = self.velocity_filter_beta
            self.theta_dot_f = (1.0 - b) * self.theta_dot_f + b * theta_dot
            self.alpha_dot_f = (1.0 - b) * self.alpha_dot_f + b * alpha_dot

        self.prev_theta = theta
        self.prev_alpha = alpha
        self.prev_time = now

        self.state_raw = np.array([theta, alpha, self.theta_dot_f, self.alpha_dot_f], dtype=np.float32)
        self.state_obs = self._raw_to_observation(self.state_raw)
        return self.state_raw.copy(), self.state_obs.copy()

    def measure_quiet_state(self):
        self._reset_state_history()
        raw_samples = []
        for k in range(self.reset_sample_count):
            if k > 0:
                time.sleep(self.reset_sample_dt)
            raw_state, _ = self.read_state()
            raw_samples.append(raw_state)

        raw_samples = np.array(raw_samples, dtype=np.float32)
        measured = raw_samples[-1].copy()
        measured[2] = float(np.median(raw_samples[1:, 2])) if len(raw_samples) > 1 else float(raw_samples[-1, 2])
        measured[3] = float(np.median(raw_samples[1:, 3])) if len(raw_samples) > 1 else float(raw_samples[-1, 3])
        obs = self._raw_to_observation(measured)
        return measured, obs

    # -------------------- calibration / sanity --------------------

    def calibrate_theta_center(self):
        self.stop()
        time.sleep(0.2)
        input("Place the arm at mechanical center (theta = 0), then press Enter... ")
        theta_raw, _ = self.read_raw_counts()
        self.theta_offset_counts = int(theta_raw)
        print(f"CALIB theta_offset_counts = {self.theta_offset_counts}")

    def calibrate_alpha_down(self):
        self.stop()
        time.sleep(0.2)
        input("Place the pendulum DOWN (alpha = 0 in this script), then press Enter... ")
        _, alpha_down_raw = self.read_raw_counts()
        self.alpha_down_offset_counts = int(alpha_down_raw)
        print(f"CALIB alpha_down_offset_counts = {self.alpha_down_offset_counts}")

        input("Now place the pendulum UPRIGHT, then press Enter... ")
        _, alpha_up_raw = self.read_raw_counts()

        cpr = self.alpha_counts_per_rev
        raw_diff = abs(alpha_up_raw - alpha_down_raw)
        circular_diff = raw_diff if raw_diff <= cpr // 2 else cpr - raw_diff
        print(f"CALIB raw DOWN-UP diff = {raw_diff} counts")
        print(f"CALIB circular diff = {circular_diff} counts")
        print(f"CALIB expected diff ~ {cpr // 2} counts")
        if abs(circular_diff - cpr // 2) > 150:
            print("WARNING: DOWN and UPRIGHT are not separated by about half a turn.")
            print("WARNING: Check pendulum pose, encoder, or angle convention.")

    def sanity_check_angles(self):
        print("\nSANITY CHECK ANGLES")
        print("Convention used in this script:")
        print("  theta = 0  -> arm centered")
        print("  alpha = 0  -> pendulum down")
        print("  alpha = pi -> pendulum upright (or -pi after wrapping)")

        self.stop()
        time.sleep(0.2)
        input("Place the pendulum DOWN and the arm centered, then press Enter... ")
        self._reset_state_history()
        s_down, _ = self.read_state()
        print(
            f"DOWN  theta={s_down[0]: .3f} rad  alpha={s_down[1]: .3f} rad  "
            f"thetadot={s_down[2]: .3f}  alphadot={s_down[3]: .3f}"
        )

        input("Place the pendulum UPRIGHT and the arm centered, then press Enter... ")
        self._reset_state_history()
        s_up, _ = self.read_state()
        print(
            f"UP    theta={s_up[0]: .3f} rad  alpha={s_up[1]: .3f} rad  "
            f"thetadot={s_up[2]: .3f}  alphadot={s_up[3]: .3f}"
        )
        print("Expected: DOWN -> alpha near 0, UPRIGHT -> alpha near pi or -pi after wrapping.")

    # -------------------- reset / step / reward --------------------

    def apply_reset_nudge(self, theta):
        if not self.is_card_ready():
            return
        direction = 1.0 if theta <= 0.0 else -1.0
        pulse = direction * self.reset_nudge_voltage
        try:
            self.send_voltage(pulse)
            time.sleep(self.reset_nudge_time)
        finally:
            self.stop()
            time.sleep(0.15)

    def reset(self, desired_mode="neardown", strict_match=True, require_manual_prompt=False):
        if not self.is_card_ready():
            self.open_card()

        self.stop()
        time.sleep(0.2)
        self.step_count = 0

        last_measured = None
        last_obs = None

        for attempt in range(1, self.reset_max_tries + 1):
            if require_manual_prompt:
                print("\nRESET")
                print(self.reset_instruction(desired_mode))
                input("Press Enter when the rig is in place and quiet... ")

            self.stop()
            time.sleep(0.15)
            measured_raw, measured_obs = self.measure_quiet_state()
            last_measured = measured_raw.copy()
            last_obs = measured_obs.copy()

            theta, alpha, theta_dot, alpha_dot = measured_raw
            measured_mode = self.classify_init_mode(alpha)
            alpha_down = abs(self.wrap_to_pi(alpha))

            theta_ok = abs(theta) <= 0.90
            theta_dot_ok = abs(theta_dot) <= 2.5
            alpha_dot_ok = abs(alpha_dot) <= 4.0

            if strict_match:
                if desired_mode == "neardown" and attempt >= self.reset_accept_midangle_after:
                    mode_ok = (measured_mode == "neardown") or (
                        measured_mode == "midangle" and alpha_down <= np.deg2rad(85.0)
                    )
                else:
                    mode_ok = (measured_mode == desired_mode)
            else:
                mode_ok = True

            accept = theta_ok and theta_dot_ok and alpha_dot_ok and mode_ok

            print(
                f"RESET attempt {attempt}/{self.reset_max_tries} | desired={desired_mode} measured={measured_mode} | "
                f"theta={theta: .3f}, alpha={alpha: .3f}, thetadot={theta_dot: .3f}, alphadot={alpha_dot: .3f}"
            )

            if accept:
                self.state_raw = measured_raw.copy()
                self.state_obs = measured_obs.copy()
                self.last_reset_mode = measured_mode
                self.last_reset_measurement = measured_raw.copy()
                return self.state_obs.copy(), True, {
                    "desired_mode": desired_mode,
                    "init_mode": measured_mode,
                    "init_raw_state": measured_raw.copy(),
                }

            print("Reset state rejected.")
            if not theta_ok:
                print("  - Arm not centered enough.")
            if not theta_dot_ok:
                print("  - Arm still moving too much.")
            if not alpha_dot_ok:
                print("  - Pendulum still moving too much.")
            if not mode_ok:
                print("  - Start angle class does not match the requested curriculum target.")

            if (not require_manual_prompt) and attempt >= self.reset_nudge_after:
                if measured_mode in ("neardown", "midangle") and abs(theta) <= 1.2 and abs(theta_dot) <= 1.5 and abs(alpha_dot) <= 1.5:
                    print("Applying automatic reset nudge.")
                    self.apply_reset_nudge(theta)
                else:
                    time.sleep(0.2)
            elif not require_manual_prompt:
                time.sleep(0.2)

        print("RESET failed after multiple attempts.")
        if last_measured is not None:
            print(
                f"Last measured state: theta={last_measured[0]: .3f}, alpha={last_measured[1]: .3f}, "
                f"thetadot={last_measured[2]: .3f}, alphadot={last_measured[3]: .3f}"
            )
        self.last_reset_mode = None
        self.last_reset_measurement = last_measured.copy() if last_measured is not None else None
        return (last_obs.copy() if last_obs is not None else np.zeros(self.state_dim, dtype=np.float32)), False, {
            "desired_mode": desired_mode,
            "init_mode": "resetfailed",
            "init_raw_state": last_measured.copy() if last_measured is not None else None,
        }

    def send_voltage(self, action):
        if not self.is_card_ready():
            raise RuntimeError("QUBE card is not open or valid")
        action = float(np.asarray(action).squeeze())
        action = float(np.clip(action, -self.max_voltage, self.max_voltage))
        self.analog_output_buffer[0] = action
        try:
            self.card.write_analog(
                self.analog_output_channels,
                len(self.analog_output_channels),
                self.analog_output_buffer,
            )
        except HILError as e:
            print("Failed to write motor voltage")
            print("Error code:", e.errorcode)
            print("Error message:", e.get_error_message())
            raise
        return action

    def done_reason(self, raw_state):
        theta, alpha, theta_dot, alpha_dot = raw_state
        if abs(theta) > self.theta_limit:
            return "thetalimit"
        if abs(theta_dot) > self.theta_dot_limit:
            return "thetadotlimit"
        if abs(alpha_dot) > self.alpha_dot_limit:
            return "alphadotlimit"
        if self.bottom_dwell_count >= self.bottom_dwell_limit:
            return "bottomdwell"
        if self.step_count >= self.max_steps:
            return "timeout"
        return None

    def compute_reward(self, raw_state, action, done_reason):
        theta, alpha, theta_dot, alpha_dot = raw_state
        alpha_err_up = self.alpha_upright_error(alpha)
        abs_alpha_down = abs(self.wrap_to_pi(alpha))

        if done_reason == "thetalimit":
            return -35.0
        if done_reason in ("thetadotlimit", "alphadotlimit"):
            return -25.0
        if done_reason == "bottomdwell":
            return -18.0

        # Swing-up shaping:
        # - zero at bottom to remove the dead flat negative trap
        # - positive when climbing toward upright
        swing_term = 2.4 * (1.0 - np.cos(alpha))

        # Reward leaving the lower dead zone, but gently.
        travel_term = 0.6 * np.clip(abs(alpha) / np.pi, 0.0, 1.0)

        # Stronger anti-stuck penalty when the system lingers near bottom with little motion.
        stuck_penalty = 0.0
        if abs_alpha_down < np.deg2rad(12.0) and abs(alpha_dot) < 0.8 and abs(theta_dot) < 0.8:
            dwell_ratio = min(1.0, self.bottom_dwell_count / max(1, self.bottom_dwell_limit))
            stuck_penalty = 0.20 + 0.80 * dwell_ratio

        theta_penalty = 0.35 * (theta / self.theta_limit) ** 2
        theta_dot_penalty = 0.0018 * (theta_dot ** 2)
        alpha_dot_penalty = 0.0008 * (alpha_dot ** 2)
        action_penalty = 0.0010 * (float(action) ** 2)

        reward = swing_term + travel_term - stuck_penalty
        reward -= theta_penalty + theta_dot_penalty + alpha_dot_penalty + action_penalty

        # Upright capture / stabilization bonuses.
        if abs(alpha_err_up) < np.deg2rad(25.0):
            reward += 1.5
        if abs(alpha_err_up) < np.deg2rad(12.0) and abs(theta) < np.deg2rad(25.0):
            reward += 3.0
        if abs(alpha_err_up) < np.deg2rad(6.0) and abs(theta) < np.deg2rad(12.0):
            reward += 5.0
        if abs(alpha_err_up) < np.deg2rad(18.0) and abs(theta) < np.deg2rad(22.0):
            reward += 1.2
        if abs(alpha_err_up) < np.deg2rad(10.0) and abs(theta) < np.deg2rad(14.0):
            reward += 1.8

        return float(reward)

    def step(self, action):
        if not self.is_card_ready():
            raise RuntimeError("QUBE card is not valid during step")

        self.step_count += 1
        executed_action = self.send_voltage(action)
        time.sleep(self.dt)

        raw_state, obs_state = self.read_state()
        self.state_raw = raw_state.copy()
        self.state_obs = obs_state.copy()

        abs_alpha_down = abs(self.wrap_to_pi(raw_state[1]))
        if abs_alpha_down < np.deg2rad(12.0) and abs(raw_state[2]) < 0.8 and abs(raw_state[3]) < 0.9:
            self.bottom_dwell_count += 1
        else:
            self.bottom_dwell_count = 0

        done_reason = self.done_reason(raw_state)
        done = done_reason is not None
        reward = self.compute_reward(raw_state, executed_action, done_reason)

        info = {
            "executed_action": float(executed_action),
            "done_reason": done_reason,
            "raw_state": raw_state.copy(),
        }
        return obs_state.copy(), float(reward), bool(done), info


# ============================================================
# REINFORCE agent with value baseline
# ============================================================

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim=1, hidden_dim=96, action_limit=3.0):
        super().__init__()
        self.action_limit = float(action_limit)
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.6))

    def forward(self, state, std_scale=1.0):
        x = self.net(state)
        mean = torch.tanh(self.mean_head(x)) * self.action_limit
        log_std = torch.clamp(self.log_std, -2.5, 0.3)
        std = torch.exp(log_std).expand_as(mean) * std_scale
        return mean, std


class ValueNetwork(nn.Module):
    def __init__(self, state_dim, hidden_dim=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state):
        return self.net(state)


class ReinforceBaselineAgent:
    def __init__(
        self,
        state_dim,
        action_dim=1,
        action_limit=3.0,
        gamma=0.99,
        policy_lr=1e-4,
        value_lr=5e-4,
        entropy_coef=1e-3,
    ):
        self.gamma = float(gamma)
        self.action_limit = float(action_limit)
        self.entropy_coef = float(entropy_coef)

        self.policy = PolicyNetwork(state_dim, action_dim, hidden_dim=96, action_limit=action_limit)
        self.value_net = ValueNetwork(state_dim, hidden_dim=96)

        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=policy_lr)
        self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=value_lr)

    def get_std_scale(self, episode_idx, total_episodes, start=0.85, end=0.45):
        if total_episodes <= 1:
            return start
        ratio = np.clip(episode_idx / max(total_episodes - 1, 1), 0.0, 1.0)
        return float(start + ratio * (end - start))

    def sample_action(self, state, episode_idx=0, total_episodes=1, deterministic=False):
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        std_scale = self.get_std_scale(episode_idx, total_episodes)
        mean, std = self.policy(state_tensor, std_scale=std_scale)

        if deterministic:
            sampled_action = mean
            raw_action_for_logprob = mean
        else:
            dist = Normal(mean, std)
            sampled_action = dist.sample()
            raw_action_for_logprob = sampled_action

        clipped_action = torch.clamp(sampled_action, -self.action_limit, self.action_limit)
        return (
            clipped_action.squeeze(0).detach().cpu().numpy(),
            raw_action_for_logprob.squeeze(0).detach().cpu().numpy(),
            float(std_scale),
        )

    def compute_returns(self, rewards):
        returns = []
        G = 0.0
        for r in reversed(rewards):
            G = float(r) + self.gamma * G
            returns.insert(0, G)
        return np.array(returns, dtype=np.float32)

    def update_batch(self, batch_states, batch_sampled_actions, batch_returns, episode_idx, total_episodes):
        states_tensor = torch.tensor(np.array(batch_states), dtype=torch.float32)
        actions_tensor = torch.tensor(np.array(batch_sampled_actions), dtype=torch.float32)
        returns_tensor = torch.tensor(np.array(batch_returns), dtype=torch.float32).unsqueeze(-1)

        if actions_tensor.ndim == 1:
            actions_tensor = actions_tensor.unsqueeze(-1)

        if len(returns_tensor) > 1:
            returns_tensor = (returns_tensor - returns_tensor.mean()) / (returns_tensor.std() + 1e-8)

        values = self.value_net(states_tensor)
        advantages = returns_tensor - values.detach()
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        std_scale = self.get_std_scale(episode_idx, total_episodes)
        mean, std = self.policy(states_tensor, std_scale=std_scale)
        dist = Normal(mean, std)
        log_probs = dist.log_prob(actions_tensor).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True).mean()

        policy_loss = -(log_probs * advantages).mean() - self.entropy_coef * entropy
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.policy_optimizer.step()

        value_pred = self.value_net(states_tensor)
        value_loss = nn.MSELoss()(value_pred, returns_tensor)
        self.value_optimizer.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), 1.0)
        self.value_optimizer.step()

        return float(policy_loss.item()), float(value_loss.item()), float(entropy.item()), float(std_scale)

    def save(self, path):
        payload = {
            "policy": self.policy.state_dict(),
            "value_net": self.value_net.state_dict(),
        }
        torch.save(payload, path)

    def load(self, path):
        payload = torch.load(path, map_location="cpu")
        self.policy.load_state_dict(payload["policy"])
        self.value_net.load_state_dict(payload["value_net"])


# ============================================================
# Training / evaluation helpers
# ============================================================

def choose_training_reset_mode(episode_idx, total_episodes):
    ratio = 0.0 if total_episodes <= 1 else episode_idx / max(total_episodes - 1, 1)

    if ratio < 0.25:
        modes = ["neardown", "midangle", "nearupright"]
        probs = [0.55, 0.25, 0.20]
    elif ratio < 0.70:
        modes = ["neardown", "midangle", "nearupright"]
        probs = [0.45, 0.25, 0.30]
    else:
        modes = ["neardown", "midangle", "nearupright"]
        probs = [0.40, 0.20, 0.40]

    return random.choices(modes, probs, k=1)[0]



def run_one_episode(env, agent, episode_idx, total_episodes, deterministic=False, desired_mode=None):
    states = []
    sampled_actions = []
    rewards = []

    if desired_mode is None:
        desired_mode = "neardown"

    state, reset_ok, reset_info = env.reset(
        desired_mode=desired_mode,
        strict_match=True,
        require_manual_prompt=False,
    )

    total_reward = 0.0
    raw_state0 = reset_info.get("init_raw_state")
    if raw_state0 is None:
        raw_state0 = np.zeros(4, dtype=np.float32)

    raw_min = raw_state0.copy()
    raw_max = raw_state0.copy()
    action_min = float("inf")
    action_max = float("-inf")
    done_reason = None
    used_std = 0.0
    upright_band_alpha = np.deg2rad(18.0)
    upright_band_theta = np.deg2rad(22.0)
    upright_steps = 0
    current_upright_streak = 0
    longest_upright_streak = 0

    if not reset_ok:
        return {
            "states": [],
            "sampled_actions": [],
            "rewards": [],
            "returns": np.array([], dtype=np.float32),
            "total_reward": None,
            "raw_min": raw_min,
            "raw_max": raw_max,
            "action_min": 0.0,
            "action_max": 0.0,
            "episode_length": 0,
            "done_reason": "resetfailed",
            "used_std": 0.0,
            "desired_mode": desired_mode,
            "init_mode": reset_info.get("init_mode", "resetfailed"),
            "upright_hold_time_sec": 0.0,
            "longest_upright_streak_sec": 0.0,
        }

    try:
        for t in range(env.max_steps):
            action_to_apply, sampled_action, used_std = agent.sample_action(
                state,
                episode_idx=episode_idx,
                total_episodes=total_episodes,
                deterministic=deterministic,
            )
            new_state, reward, done, info = env.step(action_to_apply)

            states.append(state.copy())
            sampled_actions.append(np.array(sampled_action, dtype=np.float32).copy())
            rewards.append(float(reward))
            total_reward += float(reward)

            raw_s = info["raw_state"]
            raw_min = np.minimum(raw_min, raw_s)
            raw_max = np.maximum(raw_max, raw_s)
            a = float(info["executed_action"])
            action_min = min(action_min, a)
            action_max = max(action_max, a)

            alpha_err_up = abs(env.alpha_upright_error(raw_s[1]))
            theta_abs = abs(raw_s[0])
            if alpha_err_up <= upright_band_alpha and theta_abs <= upright_band_theta:
                upright_steps += 1
                current_upright_streak += 1
                longest_upright_streak = max(longest_upright_streak, current_upright_streak)
            else:
                current_upright_streak = 0

            state = new_state
            done_reason = info["done_reason"]
            if done:
                break
    finally:
        env.stop()

    returns = agent.compute_returns(rewards)
    return {
        "states": states,
        "sampled_actions": sampled_actions,
        "rewards": rewards,
        "returns": returns,
        "total_reward": total_reward,
        "raw_min": raw_min,
        "raw_max": raw_max,
        "action_min": 0.0 if len(rewards) == 0 else action_min,
        "action_max": 0.0 if len(rewards) == 0 else action_max,
        "episode_length": len(rewards),
        "done_reason": done_reason if done_reason is not None else "timeout",
        "used_std": used_std,
        "desired_mode": desired_mode,
        "init_mode": reset_info.get("init_mode", "unknown"),
        "upright_hold_time_sec": float(upright_steps * env.dt),
        "longest_upright_streak_sec": float(longest_upright_streak * env.dt),
    }



def evaluate_policy(
    env,
    agent,
    episode_idx,
    total_episodes,
    n_eval_episodes=5,
    success_alpha_deg=18.0,
    success_theta_deg=22.0,
    hold_time_sec=0.5,
):
    alpha_success = np.deg2rad(success_alpha_deg)
    theta_success = np.deg2rad(success_theta_deg)
    hold_steps_required = max(1, int(round(hold_time_sec / env.dt)))

    success_count = 0
    rewards = []

    print("\nEVALUATION (deterministic, bottom-start objective)")
    for ep in range(n_eval_episodes):
        state, reset_ok, reset_info = env.reset(
            desired_mode="neardown",
            strict_match=True,
            require_manual_prompt=False,
        )
        if not reset_ok:
            print(f"EVAL {ep + 1}/{n_eval_episodes} skipped | resetfailed")
            continue

        total_reward = 0.0
        hold_count = 0
        success = False
        done_reason = "timeout"
        step_idx = -1

        try:
            for step_idx in range(env.max_steps):
                action, _, _ = agent.sample_action(
                    state,
                    episode_idx=episode_idx,
                    total_episodes=total_episodes,
                    deterministic=True,
                )
                new_state, reward, done, info = env.step(action)
                total_reward += float(reward)

                raw_state = info["raw_state"]
                alpha_err = abs(env.alpha_upright_error(raw_state[1]))
                theta_err = abs(raw_state[0])
                if alpha_err <= alpha_success and theta_err <= theta_success:
                    hold_count += 1
                else:
                    hold_count = 0

                if hold_count >= hold_steps_required:
                    success = True
                    done_reason = "uprighthold"
                    break

                state = new_state
                done_reason = info["done_reason"] if info["done_reason"] is not None else "timeout"
                if done:
                    break
        finally:
            env.stop()

        success_count += int(success)
        rewards.append(total_reward)
        print(
            f"EVAL {ep + 1}/{n_eval_episodes} | init={reset_info.get('init_mode', 'unknown')} | "
            f"reward={total_reward: .3f} | len={step_idx + 1:03d} | done={done_reason} | success={success}"
        )

    mean_reward = float(np.mean(rewards)) if len(rewards) > 0 else float("nan")
    std_reward = float(np.std(rewards)) if len(rewards) > 0 else float("nan")
    success_rate = float(success_count / max(n_eval_episodes, 1))

    print(f"Eval mean reward = {mean_reward: .3f}")
    print(f"Eval std reward  = {std_reward: .3f}")
    print(f"Success count    = {success_count}/{n_eval_episodes}")

    return {
        "success_count": success_count,
        "success_rate": success_rate,
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "n_eval_episodes": n_eval_episodes,
    }



def train(
    env,
    agent,
    n_episodes=200,
    batch_episodes=10,
    window=10,
    eval_every=20,
    eval_episodes=5,
    best_model_path="output/best_qube_reinforce_hw.pt",
    log_dir="output/tensorboard/qube_reinforce_hw",
):
    writer = SummaryWriter(log_dir=log_dir)
    reward_history = []
    mode_reward_history = defaultdict(list)
    batch_states, batch_actions, batch_returns = [], [], []
    training_total_reward = 0.0
    done_reason_map = {
        None: 0,
        "thetalimit": 1,
        "thetadotlimit": 2,
        "alphadotlimit": 3,
        "bottomdwell": 4,
        "timeout": 5,
        "resetfailed": 6,
    }

    best_score = (-1.0, -1e18)  # (success_rate, mean_reward)

    try:
        for episode in range(n_episodes):
            desired_mode = choose_training_reset_mode(episode, n_episodes)
            ep_data = run_one_episode(
                env,
                agent,
                episode_idx=episode,
                total_episodes=n_episodes,
                deterministic=False,
                desired_mode=desired_mode,
            )

            step = episode + 1

            if ep_data["total_reward"] is None:
                writer.add_scalar("Episode/done_reason", done_reason_map["resetfailed"], step)
                print(
                    f"Episode {step}/{n_episodes} skipped | desired={desired_mode} | done=resetfailed"
                )
                continue

            reward_history.append(ep_data["total_reward"])
            mode_reward_history[ep_data["init_mode"]].append(ep_data["total_reward"])
            training_total_reward += float(ep_data["total_reward"])

            batch_states.extend(ep_data["states"])
            batch_actions.extend(ep_data["sampled_actions"])
            batch_returns.extend(ep_data["returns"].tolist())

            did_update = False
            policy_loss = value_loss = entropy = std_scale = None
            if ((episode + 1) % batch_episodes == 0) and len(batch_states) > 0:
                policy_loss, value_loss, entropy, std_scale = agent.update_batch(
                    batch_states,
                    batch_actions,
                    batch_returns,
                    episode_idx=episode,
                    total_episodes=n_episodes,
                )
                batch_states, batch_actions, batch_returns = [], [], []
                did_update = True

            ma = moving_average(reward_history, window=window)
            ma_value = float(ma[-1]) if len(ma) > 0 else float(ep_data["total_reward"])

            writer.add_scalar("Reward/episode", float(ep_data["total_reward"]), step)
            writer.add_scalar(f"Reward/moving_avg_{window}", ma_value, step)
            writer.add_scalar("Reward/cumulative", training_total_reward, step)
            writer.add_scalar("Episode/length", int(ep_data["episode_length"]), step)
            writer.add_scalar("State/theta_max_abs", max(abs(float(ep_data["raw_min"][0])), abs(float(ep_data["raw_max"][0]))), step)
            writer.add_scalar("State/alpha_max_abs", max(abs(float(ep_data["raw_min"][1])), abs(float(ep_data["raw_max"][1]))), step)
            writer.add_scalar("Action/max_abs", max(abs(float(ep_data["action_min"])), abs(float(ep_data["action_max"]))), step)
            writer.add_scalar("Episode/done_reason", done_reason_map.get(ep_data["done_reason"], -1), step)
            writer.add_scalar("Policy/used_std", float(ep_data["used_std"]), step)
            writer.add_scalar("Episode/upright_hold_time_sec", float(ep_data["upright_hold_time_sec"]), step)
            writer.add_scalar("Episode/longest_upright_streak_sec", float(ep_data["longest_upright_streak_sec"]), step)

            if ep_data["init_mode"] == "neardown":
                writer.add_scalar("Reward/by_mode_neardown", float(ep_data["total_reward"]), step)
            elif ep_data["init_mode"] == "midangle":
                writer.add_scalar("Reward/by_mode_midangle", float(ep_data["total_reward"]), step)
            elif ep_data["init_mode"] == "nearupright":
                writer.add_scalar("Reward/by_mode_nearupright", float(ep_data["total_reward"]), step)

            for mode_name in ("neardown", "midangle", "nearupright"):
                if len(mode_reward_history[mode_name]) > 0:
                    mode_ma = moving_average(mode_reward_history[mode_name], window=min(window, len(mode_reward_history[mode_name])))
                    writer.add_scalar(f"RewardMovingAvgByMode/{mode_name}", float(mode_ma[-1]), step)

            msg = (
                f"Episode {step}/{n_episodes} | desired={ep_data['desired_mode']} | init={ep_data['init_mode']} | "
                f"reward={ep_data['total_reward']: .3f} | movingavg{window}={ma_value: .3f} | "
                f"len={ep_data['episode_length']:03d} | done={ep_data['done_reason']} | "
                f"action range [{ep_data['action_min']: .3f}, {ep_data['action_max']: .3f}] | "
                f"theta range [{ep_data['raw_min'][0]: .3f}, {ep_data['raw_max'][0]: .3f}] | "
                f"alpha range [{ep_data['raw_min'][1]: .3f}, {ep_data['raw_max'][1]: .3f}] | "
                f"usedstd={ep_data['used_std']: .3f}"
            )

            for mode_name in ("neardown", "midangle", "nearupright"):
                if len(mode_reward_history[mode_name]) > 0:
                    mode_ma = moving_average(mode_reward_history[mode_name], window=min(window, len(mode_reward_history[mode_name])))
                    msg += f" | {mode_name}ma={float(mode_ma[-1]): .1f}"

            if did_update:
                writer.add_scalar("Loss/policy", float(policy_loss), step)
                writer.add_scalar("Loss/value", float(value_loss), step)
                writer.add_scalar("Policy/entropy", float(entropy), step)
                writer.add_scalar("Policy/std_scale", float(std_scale), step)
                msg += (
                    f" | policy loss={policy_loss: .4f} | value loss={value_loss: .4f} | "
                    f"entropy={entropy: .4f} | stdscale={std_scale: .3f}"
                )
            print(msg)

            if ((episode + 1) % eval_every == 0) or (episode == n_episodes - 1):
                eval_info = evaluate_policy(
                    env,
                    agent,
                    episode_idx=episode,
                    total_episodes=n_episodes,
                    n_eval_episodes=eval_episodes,
                )
                writer.add_scalar("Eval/mean_reward", float(eval_info["mean_reward"]), step)
                writer.add_scalar("Eval/std_reward", float(eval_info["std_reward"]), step)
                writer.add_scalar("Eval/success_rate", float(eval_info["success_rate"]), step)
                writer.add_scalar("Eval/success_count", int(eval_info["success_count"]), step)
                score = (eval_info["success_rate"], eval_info["mean_reward"])
                if score > best_score:
                    best_score = score
                    agent.save(best_model_path)
                    print(
                        f"Saved new best checkpoint -> {best_model_path} | "
                        f"success_rate={eval_info['success_rate']: .3f} | mean_reward={eval_info['mean_reward']: .3f}"
                    )

        if len(batch_states) > 0:
            policy_loss, value_loss, entropy, std_scale = agent.update_batch(
                batch_states,
                batch_actions,
                batch_returns,
                episode_idx=max(n_episodes - 1, 0),
                total_episodes=n_episodes,
            )
            writer.add_scalar("Loss/policy", float(policy_loss), n_episodes)
            writer.add_scalar("Loss/value", float(value_loss), n_episodes)
            writer.add_scalar("Policy/entropy", float(entropy), n_episodes)
            writer.add_scalar("Policy/std_scale", float(std_scale), n_episodes)
            print(
                f"Final partial batch update | policy loss={policy_loss: .4f} | "
                f"value loss={value_loss: .4f} | entropy={entropy: .4f} | stdscale={std_scale: .3f}"
            )
    finally:
        writer.flush()
        writer.close()

    return reward_history

# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    RUN_CALIBRATION = False
    RUN_SANITY_CHECK = False
    RUN_TRAINING = True
    RUN_FINAL_EVAL = True
    LOAD_BEST_BEFORE_TRAINING = True
    LOAD_BEST_BEFORE_FINAL_EVAL = True

    set_seed(0)
    os.makedirs("output", exist_ok=True)

    env = QubeServo3Env(
        card_identifier="0",
        dt=0.01,
        max_voltage=3.0,
        max_steps=700,
        theta_limit=3.0,
        theta_dot_limit=80.0,
        alpha_dot_limit=120.0,
        theta_counts_per_rev=2048,
        alpha_counts_per_rev=2048,
        theta_offset_counts=0,
        alpha_down_offset_counts=0,
        velocity_filter_beta=0.25,
        reset_sample_count=6,
        reset_sample_dt=0.03,
        reset_max_tries=10,
        reset_accept_midangle_after=4,
        reset_nudge_after=7,
        reset_nudge_voltage=0.8,
        reset_nudge_time=0.10,
    )

    agent = ReinforceBaselineAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        action_limit=env.max_voltage,
        gamma=0.99,
        policy_lr=1e-4,
        value_lr=5e-4,
        entropy_coef=1e-3,
    )

    best_model_path = "output/best_qube_reinforce_hw.pt"

    try:
        if RUN_CALIBRATION:
            env.calibrate_theta_center()
            env.calibrate_alpha_down()
            print("\nCalibrated offsets:")
            print(f"theta_offset_counts = {env.theta_offset_counts}")
            print(f"alpha_down_offset_counts = {env.alpha_down_offset_counts}")
            print("You can hardcode these values later and set RUN_CALIBRATION = False.")

        if RUN_SANITY_CHECK:
            env.sanity_check_angles()

        if RUN_TRAINING:
            if LOAD_BEST_BEFORE_TRAINING and os.path.exists(best_model_path):
                agent.load(best_model_path)
                print(f"Loaded best checkpoint from {best_model_path} before stage-2 training.")

            train(
                env,
                agent,
                n_episodes=80,
                batch_episodes=10,
                window=10,
                eval_every=20,
                eval_episodes=5,
                best_model_path=best_model_path,
                log_dir="output/tensorboard/qube_reinforce_hw",
            )

        if RUN_FINAL_EVAL:
            if LOAD_BEST_BEFORE_FINAL_EVAL and os.path.exists(best_model_path):
                agent.load(best_model_path)
                print(f"\nLoaded best checkpoint from {best_model_path} for final evaluation.")

            evaluate_policy(
                env,
                agent,
                episode_idx=999999,
                total_episodes=1,
                n_eval_episodes=10,
                success_alpha_deg=18.0,
                success_theta_deg=22.0,
                hold_time_sec=0.5,
            )
    finally:
        env.close()
