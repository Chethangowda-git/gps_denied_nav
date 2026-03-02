"""
data_gen.py — Synthetic sensor data generator for GPS-denied navigation demo.

Generates:
  - Ground truth trajectory (robot's actual path)
  - Noisy odometry (velocity) measurements
  - Noisy IMU (yaw rate) measurements
  - Noisy GPS position measurements with dropout windows
  - Saves all streams to data/*.csv
"""

import numpy as np
import matplotlib.pyplot as plt
import csv
import os

# ── Reproducibility ──────────────────────────────────────────────────────────
# Fixed seed means every run produces identical data → great for debugging
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# ── Simulation Parameters ─────────────────────────────────────────────────────
DT          = 0.1        # timestep in seconds (10 Hz simulation)
TOTAL_TIME  = 60.0       # total mission duration in seconds
N_STEPS     = int(TOTAL_TIME / DT)  # total number of timesteps

# Sensor noise standard deviations
ODOM_VEL_STD   = 0.05   # odometry velocity noise (m/s)
ODOM_BIAS      = 0.02   # constant velocity bias (m/s) — models wheel slip
IMU_YAWRATE_STD = 0.01  # IMU yaw rate noise (rad/s)
IMU_BIAS        = 0.005 # constant yaw rate bias (rad/s)
GPS_POS_STD     = 0.5   # GPS position noise (meters) — fairly noisy

# GPS update rate (GPS is slower than odom/IMU)
GPS_HZ    = 1.0         # GPS updates at 1 Hz
GPS_EVERY = int(1.0 / (GPS_HZ * DT))  # every N steps, we get a GPS reading

# GPS dropout windows: list of (start_time, end_time) in seconds
# Robot is "underwater" during these windows — no GPS
GPS_DROPOUT_WINDOWS = [
    (15.0, 35.0),   # dropout from t=15s to t=35s (20 seconds)
    (45.0, 52.0),   # shorter dropout near the end
]


# ── Trajectory Generator ──────────────────────────────────────────────────────
def generate_figure8_controls(n_steps, dt):
    """
    Generates (v, omega) control inputs that trace a figure-8 path.
    Returns arrays of shape (n_steps,) for v and omega.
    """
    t = np.arange(n_steps) * dt
    v     = 1.0 * np.ones(n_steps)           # constant forward speed 1 m/s
    omega = 0.5 * np.sin(2 * np.pi * t / 20) # sinusoidal turn rate → figure-8
    return v, omega


def simulate_ground_truth(v_controls, omega_controls, dt):
    """
    Integrates the unicycle model to get the true robot pose at every timestep.
    
    Returns:
        poses: array of shape (n_steps, 3) — each row is [x, y, theta]
    """
    n = len(v_controls)
    poses = np.zeros((n, 3))  # [x, y, theta] initialized to origin
    
    for i in range(1, n):
        x, y, theta = poses[i-1]
        v     = v_controls[i-1]
        omega = omega_controls[i-1]
        
        # Unicycle model integration
        poses[i, 0] = x + v * np.cos(theta) * dt
        poses[i, 1] = y + v * np.sin(theta) * dt
        poses[i, 2] = theta + omega * dt    # heading update
    
    return poses


# ── Sensor Simulators ─────────────────────────────────────────────────────────
def simulate_odometry(v_true, omega_true):
    """
    Adds Gaussian noise + constant bias to true velocity and yaw rate.
    Models wheel encoders / odometry.
    """
    n = len(v_true)
    v_noisy     = v_true     + ODOM_BIAS     + np.random.randn(n) * ODOM_VEL_STD
    omega_noisy = omega_true + IMU_BIAS      + np.random.randn(n) * IMU_YAWRATE_STD
    return v_noisy, omega_noisy


def is_gps_available(t, dropout_windows):
    """
    Returns True if GPS is available at time t.
    GPS is blocked during any dropout window.
    """
    for (t_start, t_end) in dropout_windows:
        if t_start <= t <= t_end:
            return False
    return True


def simulate_gps(poses, dt, gps_every, dropout_windows):
    """
    Generates GPS measurements at a lower rate (GPS_HZ).
    Returns a dict: { timestep_index -> (x_meas, y_meas) }
    GPS measurements are None during dropout windows.
    """
    gps_data = {}
    n = len(poses)
    
    for i in range(0, n, gps_every):
        t = i * dt
        if is_gps_available(t, dropout_windows):
            x_true, y_true = poses[i, 0], poses[i, 1]
            x_meas = x_true + np.random.randn() * GPS_POS_STD
            y_meas = y_true + np.random.randn() * GPS_POS_STD
            gps_data[i] = (x_meas, y_meas)
        else:
            gps_data[i] = None   # marks dropout — EKF will skip update
    
    return gps_data


# ── CSV Export ────────────────────────────────────────────────────────────────
def save_to_csv(poses, v_odom, omega_odom, gps_data, dt):
    """
    Saves all sensor streams to data/*.csv for reproducibility.
    """
    os.makedirs("data", exist_ok=True)
    
    # Ground truth + odometry (high rate — every timestep)
    with open("data/sensors.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "x_true", "y_true", "theta_true",
                         "v_odom", "omega_odom"])
        for i in range(len(poses)):
            writer.writerow([
                round(i * dt, 3),
                poses[i, 0], poses[i, 1], poses[i, 2],
                v_odom[i], omega_odom[i]
            ])
    
    # GPS measurements (low rate — only at GPS steps)
    with open("data/gps.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "step", "x_gps", "y_gps", "available"])
        for step, meas in gps_data.items():
            if meas is not None:
                writer.writerow([round(step * dt, 3), step,
                                 meas[0], meas[1], True])
            else:
                writer.writerow([round(step * dt, 3), step,
                                 None, None, False])
    
    print("✅ Saved: data/sensors.csv")
    print("✅ Saved: data/gps.csv")


# ── Visualization ─────────────────────────────────────────────────────────────
def plot_scenario(poses, gps_data, dropout_windows, dt):
    """
    Plots the ground truth path and GPS measurements.
    Highlights GPS dropout periods.
    """
    os.makedirs("outputs", exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Phase 2: Sensor Data Generation", fontsize=14)
    
    # ── Left plot: XY trajectory ──
    ax = axes[0]
    ax.plot(poses[:, 0], poses[:, 1], 'b-', linewidth=1.5,
            label="Ground Truth Path", alpha=0.8)
    ax.plot(poses[0, 0], poses[0, 1], 'go', markersize=10, label="Start")
    ax.plot(poses[-1, 0], poses[-1, 1], 'rs', markersize=10, label="End")
    
    # Plot GPS measurements (color-coded by availability)
    for step, meas in gps_data.items():
        if meas is not None:
            ax.plot(meas[0], meas[1], 'r+', markersize=6, alpha=0.5)
    
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("XY Trajectory + GPS Measurements")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # ── Right plot: GPS availability over time ──
    ax2 = axes[1]
    t_arr = np.arange(N_STEPS) * dt
    gps_available = np.array([
        1 if is_gps_available(t, dropout_windows) else 0
        for t in t_arr
    ])
    ax2.fill_between(t_arr, gps_available, alpha=0.4,
                     color='green', label="GPS Available")
    ax2.fill_between(t_arr, 1 - gps_available, alpha=0.4,
                     color='red', label="GPS Dropout (Underwater)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("GPS Status")
    ax2.set_title("GPS Availability Over Time")
    ax2.set_ylim(-0.1, 1.5)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("outputs/phase2_sensor_data.png", dpi=150)
    plt.show()
    print("✅ Saved: outputs/phase2_sensor_data.png")


# ── Main ──────────────────────────────────────────────────────────────────────
def generate_scenario():
    """
    Full pipeline: generate trajectory → simulate sensors → save → plot.
    Returns all data for use by other modules.
    """
    print("🚀 Generating scenario...")
    
    # 1. Generate control inputs (v, omega) for a figure-8 path
    v_true, omega_true = generate_figure8_controls(N_STEPS, DT)
    
    # 2. Integrate to get ground truth poses [x, y, theta]
    poses = simulate_ground_truth(v_true, omega_true, DT)
    print(f"   Ground truth: {N_STEPS} steps, {TOTAL_TIME}s mission")
    
    # 3. Simulate noisy odometry + IMU
    v_odom, omega_odom = simulate_odometry(v_true, omega_true)
    print(f"   Odometry noise: std={ODOM_VEL_STD}, bias={ODOM_BIAS}")
    
    # 4. Simulate GPS with dropouts
    gps_data = simulate_gps(poses, DT, GPS_EVERY, GPS_DROPOUT_WINDOWS)
    n_gps = sum(1 for v in gps_data.values() if v is not None)
    print(f"   GPS readings: {n_gps} available, "
          f"{len(gps_data) - n_gps} dropped (underwater)")
    
    # 5. Save to CSV
    save_to_csv(poses, v_odom, omega_odom, gps_data, DT)
    
    # 6. Plot
    plot_scenario(poses, gps_data, GPS_DROPOUT_WINDOWS, DT)
    
    return poses, v_odom, omega_odom, gps_data


if __name__ == "__main__":
    generate_scenario()