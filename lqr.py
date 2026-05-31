from quanser.hardware import HIL, HILError, Clock
import numpy as np
import time
from scipy.linalg import solve_discrete_are


control_motor_channels = np.array([0], dtype=np.uint32)
activate_motor_channels = np.array([0], dtype=np.uint32)
encoder_channels = np.array([0, 1], dtype=np.uint32)

FREQUENCY = 500
DURATION = 30

def wrap_to_pi(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi

def saturate(u, umin=-2.0, umax=2.0):
    return float(np.clip(u, umin, umax))

Km = 0.042
Rm = 8.4
g = 9.81

Dr = 4.0e-5
Dp = 9.0e-6

mp = 0.024
Lp = 0.129
Lr = 0.085
Jr = 5.72e-5
Jp = 3.33e-5

COUNTS_PER_REV = 2048.0
COUNTS_TO_RAD = 2.0 * np.pi / COUNTS_PER_REV

THETA_SIGN = 1.0
ALPHA_SIGN = -1.0

ALPHA_LQR_LIMIT = np.deg2rad(20.0)

Jt = (Jp + 0.25 * mp * Lp**2) * (Jr + mp * Lr**2) - 0.25 * (mp * Lp * Lr)**2

A = np.array([
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
    [0.0,
     (mp**2 * Lp**2 * Lr * g) / (4.0 * Jt),
     -((Jp + 0.25 * mp * Lp**2) * (Dr + Km**2 / Rm)) / Jt,
     -(mp * Lp * Lr * Dp) / (2.0 * Jt)],
    [0.0,
     (mp * Lp * g * (Jr + mp * Lr**2)) / (2.0 * Jt),
     -(mp * Lp * Lr * (Dr + Km**2 / Rm)) / (2.0 * Jt),
     -((Jr + mp * Lr**2) * Dp) / Jt]
], dtype=float)

B = np.array([
    [0.0],
    [0.0],
    [Km * (Jp + 0.25 * mp * Lp**2) / (Rm * Jt)],
    [Km * mp * Lp * Lr / (2.0 * Rm * Jt)]
], dtype=float)

Ts = 1.0 / FREQUENCY
Ad = np.eye(4) + Ts * A
Bd = Ts * B

Q = np.diag([10.0, 100.0, 1.0, 1.0])
R = np.array([[1.0]])

P = solve_discrete_are(Ad, Bd, Q, R)
K = np.linalg.inv(R + Bd.T @ P @ Bd) @ (Bd.T @ P @ Ad)

print("K =", K)
print("Closed-loop eigenvalues =", np.linalg.eigvals(Ad - Bd @ K))

def LQR_control(card: HIL):
    encoder_counts = np.zeros(len(encoder_channels), dtype=np.int32)
    prev_encoder_counts = np.zeros(len(encoder_channels), dtype=np.int32)
    voltage = np.array([0.0], dtype=np.float64)

    samples_in_buffer = FREQUENCY
    read_task = card.task_create_encoder_reader(
        samples_in_buffer,
        encoder_channels,
        len(encoder_channels)
    )

    total_samples = FREQUENCY * DURATION

    try:
        print(f"Tasks created (buffer={samples_in_buffer})")
        print(f"Running LQR for {DURATION} seconds at {FREQUENCY} Hz...")
        print("Place the pendulum upright before the loop starts.")

        card.task_start(read_task, Clock.HARDWARE_CLOCK_0, FREQUENCY, total_samples)
        print("Read task started")

        card.task_read_encoder(read_task, 1, encoder_counts)

        theta_offset_counts = int(encoder_counts[0])
        alpha_upright_offset_counts = int(encoder_counts[1])

        prev_encoder_counts[:] = encoder_counts

        theta_dot_f = 0.0
        alpha_dot_f = 0.0
        beta = 0.85

        samples_processed = 0

        while samples_processed < total_samples:
            card.task_read_encoder(read_task, 1, encoder_counts)

            dcounts = encoder_counts - prev_encoder_counts
            prev_encoder_counts[:] = encoder_counts

            theta = THETA_SIGN * (encoder_counts[0] - theta_offset_counts) * COUNTS_TO_RAD
            alpha = ALPHA_SIGN * (encoder_counts[1] - alpha_upright_offset_counts) * COUNTS_TO_RAD

            theta = wrap_to_pi(theta)
            alpha = wrap_to_pi(alpha)

            theta_dot_meas = THETA_SIGN * dcounts[0] * COUNTS_TO_RAD * FREQUENCY
            alpha_dot_meas = ALPHA_SIGN * dcounts[1] * COUNTS_TO_RAD * FREQUENCY

            theta_dot_f = beta * theta_dot_f + (1.0 - beta) * theta_dot_meas
            alpha_dot_f = beta * alpha_dot_f + (1.0 - beta) * alpha_dot_meas

            x = np.array([
                [theta],
                [alpha],
                [theta_dot_f],
                [alpha_dot_f]
            ], dtype=float)

            if abs(alpha) < ALPHA_LQR_LIMIT:
                u_raw = float(-(K @ x).item())
                u = saturate(u_raw, -10.0, 10.0)
            else:
                u_raw = 0.0
                u = 0.0

            voltage[0] = u
            card.write_analog(control_motor_channels, 1, voltage)

            samples_processed += 1

            if samples_processed % FREQUENCY == 0:
                print(
                    f"t={samples_processed/FREQUENCY:.1f}s | "
                    f"theta={theta:.3f} rad | "
                    f"alpha={alpha:.3f} rad | "
                    f"theta_dot={theta_dot_f:.3f} rad/s | "
                    f"alpha_dot={alpha_dot_f:.3f} rad/s | "
                    f"u={u:.3f} V"
                )

        print("LQR loop completed successfully")

    except HILError as e:
        print(f"HIL Error during task: {e}: {HILError.get_error_message(e)}")
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        try:
            card.task_stop(read_task)
            card.task_delete(read_task)
            print("Tasks stopped and deleted")
        except:
            pass

        card.write_analog(control_motor_channels, 1, np.array([0.0], dtype=np.float64))
        print("Motor stopped")


if __name__ == "__main__":
    card = None
    try:
        card = HIL()
        card.open("qube_servo3_usb", "0")
        print("Card opened")

        card.write_digital(activate_motor_channels, 1, np.array([1], dtype=np.int8))
        print("Amplifier enabled")
        time.sleep(0.5)

        LQR_control(card)

    except HILError as e:
        print(f"HIL Error: {e}")
    finally:
        if card is not None:
            try:
                card.write_digital(activate_motor_channels, 1, np.array([0], dtype=np.int8))
                print("Amplifier disabled")
            except:
                pass
            card.close()
            print("Card closed")