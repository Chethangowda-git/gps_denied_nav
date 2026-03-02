"""
controller.py — Pure Pursuit waypoint following controller.

Uses EKF estimated pose (NOT ground truth) to navigate waypoints.
This is closed-loop: EKF errors affect navigation quality — realistic!

Outputs at each step:
  - v (forward velocity command)
  - omega (yaw rate command)
  - mission log: waypoint reached timestamps + tracking error
"""

import numpy as np
from ekf import normalize_angle


# ── Controller Parameters ─────────────────────────────────────────────────────
V_MAX           = 0.8    # max forward speed (m/s)
OMEGA_MAX       = 1.0    # max turn rate (rad/s)
K_HEADING       = 2.0    # heading error gain (how aggressively to steer)
GOAL_TOLERANCE  = 0.5    # waypoint reached if within this radius (m)
SLOW_DOWN_RADIUS = 1.5   # start slowing down when this close to waypoint (m)


# ── Waypoint Set ──────────────────────────────────────────────────────────────
def get_default_waypoints():
    """
    Returns a list of (x, y) waypoints for the robot to follow.
    These are spread around the figure-8 trajectory area.
    """
    return [
        ( 5.0,  2.0),
        ( 8.0,  0.0),
        ( 5.0, -2.0),
        ( 0.0, -1.0),
        (-4.0,  2.0),
        (-4.0, -2.0),
        ( 0.0,  1.0),
        ( 5.0,  2.0),   # loop back to first waypoint
    ]


# ── Pure Pursuit Controller ───────────────────────────────────────────────────
class WaypointController:
    """
    Pure Pursuit controller for waypoint tracking.

    Usage:
        controller = WaypointController(waypoints)
        v, omega = controller.step(x_est, y_est, theta_est, t)
        done = controller.mission_complete
    """

    def __init__(self, waypoints):
        """
        Args:
            waypoints: list of (x, y) tuples — target positions in order
        """
        self.waypoints      = waypoints
        self.current_wp_idx = 0          # which waypoint we're targeting
        self.mission_complete = False

        # Mission log — records when each waypoint was reached
        self.mission_log = []

        # Full step log — records v, omega, error at every timestep
        self.step_log = []


    def step(self, x, y, theta, t=None):
        """
        Computes velocity and turn rate commands given current estimated pose.

        Args:
            x, y, theta: EKF estimated pose
            t:           current time (for logging)

        Returns:
            v:     forward velocity command (m/s)
            omega: yaw rate command (rad/s)
        """
        # Mission already complete — stop the robot
        if self.mission_complete:
            return 0.0, 0.0

        # Get current target waypoint
        wx, wy = self.waypoints[self.current_wp_idx]

        # ── 1. Compute distance to waypoint ──────────────────────────────
        dx       = wx - x
        dy       = wy - y
        distance = np.sqrt(dx**2 + dy**2)

        # ── 2. Check if waypoint is reached ──────────────────────────────
        if distance < GOAL_TOLERANCE:
            self._log_waypoint_reached(self.current_wp_idx, t, distance)
            self.current_wp_idx += 1

            # All waypoints done
            if self.current_wp_idx >= len(self.waypoints):
                self.mission_complete = True
                print(f"   🏁 Mission complete at t={t:.1f}s!")
                return 0.0, 0.0

            # Move to next waypoint
            wx, wy   = self.waypoints[self.current_wp_idx]
            dx       = wx - x
            dy       = wy - y
            distance = np.sqrt(dx**2 + dy**2)

        # ── 3. Heading error ──────────────────────────────────────────────
        # Angle from robot to waypoint
        angle_to_wp    = np.arctan2(dy, dx)
        # How far off is our current heading from that angle?
        heading_error  = normalize_angle(angle_to_wp - theta)

        # ── 4. Velocity command ───────────────────────────────────────────
        # Slow down as we approach waypoint, stop if heading far off
        speed_factor = min(distance / SLOW_DOWN_RADIUS, 1.0)
        # Also reduce speed when heading error is large (turn first)
        heading_factor = max(0.2, 1.0 - abs(heading_error) / np.pi)
        v = V_MAX * speed_factor * heading_factor

        # ── 5. Turn rate command ──────────────────────────────────────────
        omega = K_HEADING * heading_error
        # Clamp to max turn rate
        omega = np.clip(omega, -OMEGA_MAX, OMEGA_MAX)

        # ── 6. Log step ───────────────────────────────────────────────────
        self.step_log.append({
            't':             t,
            'x':             x,
            'y':             y,
            'theta':         theta,
            'target_wp_idx': self.current_wp_idx,
            'wx':            wx,
            'wy':            wy,
            'distance':      distance,
            'heading_error': heading_error,
            'v':             v,
            'omega':         omega,
        })

        return v, omega


    def _log_waypoint_reached(self, wp_idx, t, final_error):
        """Records waypoint completion event."""
        wx, wy = self.waypoints[wp_idx]
        self.mission_log.append({
            'wp_idx':      wp_idx,
            'wx':          wx,
            'wy':          wy,
            't_reached':   t,
            'final_error': final_error,
        })
        print(f"   ✅ Waypoint {wp_idx+1}/{len(self.waypoints)} reached "
              f"({wx:.1f}, {wy:.1f}) at t={t:.1f}s, error={final_error:.3f}m")


    def get_mission_summary(self):
        """Returns a dict summary of the mission for metrics.json."""
        n_reached = len(self.mission_log)
        n_total   = len(self.waypoints)

        avg_error = (np.mean([e['final_error'] for e in self.mission_log])
                     if self.mission_log else None)

        return {
            'waypoints_total':   n_total,
            'waypoints_reached': n_reached,
            'mission_complete':  self.mission_complete,
            'avg_arrival_error': round(avg_error, 4) if avg_error else None,
        }