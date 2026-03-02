"""
ekf.py — Extended Kalman Filter for 2D robot pose estimation.

State:   [x, y, theta]
Predict: unicycle motion model (non-linear → needs Jacobian)
Update:  GPS position measurement (linear → H is simple)

Key design choices:
  - Angle (theta) is always normalized to [-pi, pi]
  - Covariance P is tracked throughout to visualize uncertainty growth
  - Innovation (residual) is logged for filter health monitoring
"""

import numpy as np


# ── Angle Utility ─────────────────────────────────────────────────────────────
def normalize_angle(angle):
    """
    Wraps angle to [-pi, pi].
    
    Critical for robotics — without this, a heading of 359° and 1°
    would look like they're 358° apart instead of 2°. This breaks the EKF.
    """
    return (angle + np.pi) % (2 * np.pi) - np.pi


# ── EKF Class ─────────────────────────────────────────────────────────────────
class EKF:
    """
    Extended Kalman Filter for 2D pose estimation [x, y, theta].
    
    Usage:
        ekf = EKF(x0, P0, Q, R)
        ekf.predict(v, omega, dt)          # call every timestep
        ekf.update_gps(x_gps, y_gps)      # call only when GPS available
    """

    def __init__(self, x0, P0, Q, R):
        """
        Args:
            x0: initial state [x, y, theta] — shape (3,)
            P0: initial covariance — shape (3, 3)
            Q:  process noise covariance — shape (3, 3)
            R:  GPS measurement noise covariance — shape (2, 2)
        """
        self.x = np.array(x0, dtype=float)   # state estimate
        self.P = np.array(P0, dtype=float)   # covariance matrix
        self.Q = np.array(Q,  dtype=float)   # process noise
        self.R = np.array(R,  dtype=float)   # measurement noise

        # Observation matrix H: GPS measures x and y only (not theta)
        # z = H * x  →  [x_gps, y_gps] = [[1,0,0],[0,1,0]] * [x, y, theta]
        self.H = np.array([[1, 0, 0],
                           [0, 1, 0]], dtype=float)

        # History logs — for plotting and evaluation later
        self.history = []     # list of dicts: {t, x, y, theta, px, py}
        self.innovations = [] # list of dicts: {t, innov_x, innov_y}


    # ── Predict Step ──────────────────────────────────────────────────────────
    def predict(self, v, omega, dt, t=None):
        """
        Propagates state forward using the unicycle motion model.
        Also propagates covariance using the Jacobian F.

        Args:
            v:     measured forward velocity (from odometry)
            omega: measured yaw rate (from IMU)
            dt:    timestep in seconds
        """
        x, y, theta = self.x

        # ── 1. Nonlinear state prediction (unicycle model) ────────────────
        x_new     = x + v * np.cos(theta) * dt
        y_new     = y + v * np.sin(theta) * dt
        theta_new = normalize_angle(theta + omega * dt)

        self.x = np.array([x_new, y_new, theta_new])

        # ── 2. Jacobian F — linearization of the motion model ────────────
        # F = d(f)/d(x) evaluated at current state
        # This is the "Extended" part of EKF — f is non-linear because
        # cos(theta) and sin(theta) depend on the state.
        #
        # F = [[1, 0, -v*sin(theta)*dt],
        #      [0, 1,  v*cos(theta)*dt],
        #      [0, 0,  1              ]]
        F = np.array([
            [1, 0, -v * np.sin(theta) * dt],
            [0, 1,  v * np.cos(theta) * dt],
            [0, 0,  1                     ]
        ])

        # ── 3. Covariance prediction ──────────────────────────────────────
        # P = F * P * F^T + Q
        # Q adds process noise — uncertainty grows during prediction
        self.P = F @ self.P @ F.T + self.Q

        # Log state for later analysis
        self._log(t)


    # ── Update Step ───────────────────────────────────────────────────────────
    def update_gps(self, x_gps, y_gps, t=None):
        """
        Corrects state estimate using a GPS measurement.
        Only called when GPS is available (not during dropout).

        Args:
            x_gps: GPS x measurement (meters)
            y_gps: GPS y measurement (meters)
        """
        z = np.array([x_gps, y_gps])  # measurement vector

        # ── 1. Innovation (residual) ──────────────────────────────────────
        # How far is our prediction from the GPS reading?
        # z - H*x  =  [gps_x - est_x,  gps_y - est_y]
        z_pred = self.H @ self.x
        innovation = z - z_pred

        # Log innovation for filter consistency analysis
        if t is not None:
            self.innovations.append({
                't': t,
                'innov_x': innovation[0],
                'innov_y': innovation[1]
            })

        # ── 2. Innovation covariance S ────────────────────────────────────
        # S = H * P * H^T + R
        # Combines our state uncertainty (P) with sensor noise (R)
        S = self.H @ self.P @ self.H.T + self.R

        # ── 3. Kalman Gain K ──────────────────────────────────────────────
        # K = P * H^T * S^-1
        # High K → trust GPS more (P large = we're uncertain about our pose)
        # Low K  → trust GPS less (R large = GPS is noisy)
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # ── 4. State update ───────────────────────────────────────────────
        self.x = self.x + K @ innovation
        self.x[2] = normalize_angle(self.x[2])  # always normalize theta!

        # ── 5. Covariance update ──────────────────────────────────────────
        # P = (I - K*H) * P
        # Covariance shrinks after a measurement — we know more now
        I = np.eye(3)
        self.P = (I - K @ self.H) @ self.P


    # ── Logging ───────────────────────────────────────────────────────────────
    def _log(self, t):
        """Records current state and uncertainty for later plotting."""
        self.history.append({
            't':     t,
            'x':     self.x[0],
            'y':     self.x[1],
            'theta': self.x[2],
            'px':    self.P[0, 0],   # x position variance
            'py':    self.P[1, 1],   # y position variance
        })


    # ── Helpers ───────────────────────────────────────────────────────────────
    def get_state(self):
        """Returns current state estimate [x, y, theta]."""
        return self.x.copy()

    def get_covariance(self):
        """Returns current covariance matrix (3x3)."""
        return self.P.copy()

    def get_uncertainty_radius(self):
        """
        Returns a scalar representing positional uncertainty.
        sqrt(px + py) — rough radius of the error ellipse in meters.
        """
        return np.sqrt(self.P[0, 0] + self.P[1, 1])