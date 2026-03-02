"""
run_demo.py — Phase 4: Full pipeline with EKF + Waypoint Controller.
"""

import numpy as np
import matplotlib.pyplot as plt
import csv, os, sys, json

sys.path.insert(0, os.path.dirname(__file__))

from data_gen import generate_scenario, DT, GPS_DROPOUT_WINDOWS, N_STEPS
from ekf import EKF, normalize_angle
from controller import WaypointController, get_default_waypoints


def load_sensors(sensors_csv, gps_csv):
    sensors = []
    with open(sensors_csv) as f:
        for row in csv.DictReader(f):
            sensors.append({
                't':          float(row['t']),
                'x_true':     float(row['x_true']),
                'y_true':     float(row['y_true']),
                'theta_true': float(row['theta_true']),
                'v_odom':     float(row['v_odom']),
                'omega_odom': float(row['omega_odom']),
            })
    gps_data = {}
    with open(gps_csv) as f:
        for row in csv.DictReader(f):
            step = int(row['step'])
            if row['available'] == 'True':
                gps_data[step] = (float(row['x_gps']), float(row['y_gps']))
            else:
                gps_data[step] = None
    return sensors, gps_data


def run_pipeline(sensors, gps_data, waypoints):
    """
    Runs EKF + Controller together.
    Controller uses EKF estimated pose — NOT ground truth.
    """
    # ── EKF setup ─────────────────────────────────────────────────────────
    ekf = EKF(
        x0 = [0.0, 0.0, 0.0],
        P0 = np.diag([0.1, 0.1, 0.01]),
        Q  = np.diag([0.01, 0.01, 0.001]),
        R  = np.diag([0.25, 0.25])
    )

    # ── Controller setup ───────────────────────────────────────────────────
    controller = WaypointController(waypoints)

    # ── Simulated robot pose (driven by controller commands) ───────────────
    # Note: In a real robot, controller outputs go to actuators.
    # Here we simulate the robot responding to controller commands
    # using the same unicycle model.
    robot_x, robot_y, robot_theta = 0.0, 0.0, 0.0
    controlled_path = []   # actual path taken under control

    print("🎯 Running EKF + Controller pipeline...")

    for i, s in enumerate(sensors):
        t = s['t']

        # 1. EKF predict using noisy odometry from sensor log
        ekf.predict(s['v_odom'], s['omega_odom'], DT, t=t)

        # 2. EKF update if GPS available
        if i in gps_data and gps_data[i] is not None:
            ekf.update_gps(*gps_data[i], t=t)

        # 3. Get EKF estimated pose
        x_est, y_est, theta_est = ekf.get_state()

        # 4. Controller computes commands using estimated pose
        v_cmd, omega_cmd = controller.step(x_est, y_est, theta_est, t=t)

        # 5. Simulate robot moving under controller commands (unicycle)
        robot_x     = robot_x + v_cmd * np.cos(robot_theta) * DT
        robot_y     = robot_y + v_cmd * np.sin(robot_theta) * DT
        robot_theta = normalize_angle(robot_theta + omega_cmd * DT)

        controlled_path.append((robot_x, robot_y, robot_theta, t))

        if controller.mission_complete:
            print(f"   Mission finished at step {i}/{len(sensors)}")
            break

    return ekf, controller, np.array(controlled_path)


def plot_results(sensors, ekf, controller, controlled_path, waypoints):
    """Full 4-panel results plot."""
    os.makedirs("outputs", exist_ok=True)

    t_arr     = np.array([s['t'] for s in sensors])
    x_true    = np.array([s['x_true'] for s in sensors])
    y_true    = np.array([s['y_true'] for s in sensors])

    hist      = [h for h in ekf.history if h['t'] is not None]
    x_est     = np.array([h['x'] for h in hist])
    y_est     = np.array([h['y'] for h in hist])
    t_est     = np.array([h['t'] for h in hist])
    uncertainty = np.sqrt([h['px'] + h['py'] for h in hist])

    cp_x      = controlled_path[:, 0]
    cp_y      = controlled_path[:, 1]

    min_len   = min(len(t_arr), len(x_est))
    pos_error = np.sqrt((x_true[:min_len] - x_est)**2 +
                        (y_true[:min_len] - y_est)**2)

    def shade_dropouts(ax):
        labeled = False
        for ts, te in GPS_DROPOUT_WINDOWS:
            ax.axvspan(ts, te, alpha=0.15, color='red',
                       label='GPS Dropout' if not labeled else None)
            labeled = True

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Phase 4: EKF + Waypoint Controller Results", fontsize=14)

    # ── Plot 1: Full trajectory comparison ────────────────────────────────
    ax = axes[0, 0]
    ax.plot(x_true, y_true, 'b-',  lw=2,   label="Ground Truth",     alpha=0.7)
    ax.plot(x_est,  y_est,  'r--', lw=1.5, label="EKF Estimate",     alpha=0.9)
    ax.plot(cp_x,   cp_y,   'g-',  lw=1.5, label="Controlled Path",  alpha=0.9)
    # Draw waypoints
    for idx, (wx, wy) in enumerate(waypoints):
        ax.plot(wx, wy, 'k^', markersize=8)
        ax.annotate(f"WP{idx+1}", (wx, wy),
                    textcoords="offset points", xytext=(5, 5), fontsize=7)
    ax.set_title("Trajectory: Truth vs EKF vs Controlled")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_aspect('equal')

    # ── Plot 2: Position error over time ──────────────────────────────────
    ax2 = axes[0, 1]
    ax2.plot(t_est, pos_error, 'purple', lw=1.5, label="Position Error")
    shade_dropouts(ax2)
    ax2.set_title("EKF Position Error Over Time")
    ax2.set_xlabel("Time (s)"); ax2.set_ylabel("Error (m)")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    # ── Plot 3: Uncertainty over time ─────────────────────────────────────
    ax3 = axes[1, 0]
    ax3.plot(t_est, uncertainty, 'darkorange', lw=1.5, label="Uncertainty √(Px+Py)")
    shade_dropouts(ax3)
    ax3.set_title("EKF Uncertainty (grows during dropout, shrinks with GPS)")
    ax3.set_xlabel("Time (s)"); ax3.set_ylabel("√(Px + Py) (m)")
    ax3.legend(); ax3.grid(True, alpha=0.3)

    # ── Plot 4: Controller heading error over time ─────────────────────────
    ax4 = axes[1, 1]
    step_log = controller.step_log
    if step_log:
        t_ctrl = [s['t'] for s in step_log]
        h_err  = [abs(s['heading_error']) for s in step_log]
        dist   = [s['distance'] for s in step_log]
        ax4.plot(t_ctrl, h_err,  'teal',   lw=1.5, label="|Heading Error| (rad)")
        ax4.plot(t_ctrl, dist,   'salmon', lw=1.5, label="Distance to WP (m)",
                 alpha=0.7)
        shade_dropouts(ax4)
    ax4.set_title("Controller Behavior Over Time")
    ax4.set_xlabel("Time (s)"); ax4.set_ylabel("Value")
    ax4.legend(); ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("outputs/phase4_full_results.png", dpi=150)
    plt.show()
    print("✅ Saved: outputs/phase4_full_results.png")


def print_metrics(sensors, ekf, controller):
    """Prints and saves summary metrics."""
    hist      = [h for h in ekf.history if h['t'] is not None]
    x_est     = np.array([h['x'] for h in hist])
    y_est     = np.array([h['y'] for h in hist])
    x_true    = np.array([s['x_true'] for s in sensors])
    y_true    = np.array([s['y_true'] for s in sensors])

    min_len   = min(len(x_true), len(x_est))
    pos_error = np.sqrt((x_true[:min_len] - x_est)**2 +
                        (y_true[:min_len] - y_est)**2)
    uncertainty = np.sqrt([h['px'] + h['py'] for h in hist])

    mission = controller.get_mission_summary()

    metrics = {
        "ekf": {
            "rmse_position_m":    round(float(np.sqrt(np.mean(pos_error**2))), 4),
            "max_drift_m":        round(float(np.max(pos_error)), 4),
            "max_uncertainty_m":  round(float(np.max(uncertainty)), 4),
        },
        "mission": mission
    }

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n📊 Final Metrics:")
    print(f"   EKF RMSE             : {metrics['ekf']['rmse_position_m']} m")
    print(f"   Max drift            : {metrics['ekf']['max_drift_m']} m")
    print(f"   Max uncertainty      : {metrics['ekf']['max_uncertainty_m']} m")
    print(f"   Waypoints reached    : "
          f"{mission['waypoints_reached']}/{mission['waypoints_total']}")
    print(f"   Avg arrival error    : {mission['avg_arrival_error']} m")
    print(f"   Mission complete     : {mission['mission_complete']}")
    print("✅ Saved: outputs/metrics.json")


if __name__ == "__main__":
    # 1. Generate sensor data
    generate_scenario()

    # 2. Load CSVs
    sensors, gps_data = load_sensors("data/sensors.csv", "data/gps.csv")

    # 3. Define waypoints
    waypoints = get_default_waypoints()
    print(f"\n📍 Waypoints loaded: {len(waypoints)} targets")

    # 4. Run EKF + Controller
    ekf, controller, controlled_path = run_pipeline(sensors, gps_data, waypoints)

    # 5. Plot
    plot_results(sensors, ekf, controller, controlled_path, waypoints)

    # 6. Metrics
    print_metrics(sensors, ekf, controller)