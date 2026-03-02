"""
test_ekf.py — Unit tests for EKF math correctness.

Tests cover:
  1. Angle normalization (critical edge case)
  2. Predict step: state update correctness
  3. Predict step: covariance growth
  4. GPS update: state correction
  5. GPS update: covariance shrinkage

Run with:
    pytest tests/test_ekf.py -v
"""

import sys
import os
import numpy as np
import pytest

# Make sure src/ is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from ekf import EKF, normalize_angle


# ── Helpers ───────────────────────────────────────────────────────────────────
def make_ekf(x0=None, P0=None):
    """Creates a standard EKF for testing."""
    x0 = x0 or [0.0, 0.0, 0.0]
    P0 = P0 or np.diag([1.0, 1.0, 0.1])
    Q  = np.diag([0.01, 0.01, 0.001])
    R  = np.diag([0.25, 0.25])
    return EKF(x0, P0, Q, R)


# ── Test 1: Angle normalization ───────────────────────────────────────────────
class TestAngleNormalization:

    def test_already_in_range(self):
        """Angles already in [-pi, pi] should be unchanged."""
        assert normalize_angle(0.0)       == pytest.approx(0.0)
        assert normalize_angle(np.pi/2)   == pytest.approx(np.pi/2)
        assert normalize_angle(-np.pi/2)  == pytest.approx(-np.pi/2)

    def test_wraps_above_pi(self):
        """Angles > pi should wrap to negative side."""
        # 350° should become -10°
        result = normalize_angle(np.radians(350))
        assert result == pytest.approx(np.radians(-10), abs=1e-6)

    def test_wraps_below_minus_pi(self):
        """Angles < -pi should wrap to positive side."""
        result = normalize_angle(-np.pi - 0.1)
        assert -np.pi <= result <= np.pi

    def test_full_rotation(self):
        """2*pi should normalize to 0."""
        assert normalize_angle(2 * np.pi) == pytest.approx(0.0, abs=1e-6)

    def test_heading_difference_is_short_path(self):
        """
        The difference between 350° and 10° should be 20°, not 340°.
        This is the classic robotics angle bug this function prevents.
        """
        a = np.radians(350)
        b = np.radians(10)
        diff = normalize_angle(b - a)
        assert diff == pytest.approx(np.radians(20), abs=1e-6)


# ── Test 2: Predict step — state update ───────────────────────────────────────
class TestEKFPredict:

    def test_straight_line_motion(self):
        """
        Robot at origin heading east (theta=0), moving forward at v=1.
        After one dt=1s step: x should increase by 1, y and theta unchanged.
        """
        ekf = make_ekf(x0=[0.0, 0.0, 0.0])
        ekf.predict(v=1.0, omega=0.0, dt=1.0)

        x, y, theta = ekf.get_state()
        assert x     == pytest.approx(1.0, abs=1e-6)
        assert y     == pytest.approx(0.0, abs=1e-6)
        assert theta == pytest.approx(0.0, abs=1e-6)

    def test_heading_updates_correctly(self):
        """
        Robot turning at omega=pi/2 rad/s for dt=1s should end up
        facing north (theta = pi/2).
        """
        ekf = make_ekf(x0=[0.0, 0.0, 0.0])
        ekf.predict(v=0.0, omega=np.pi/2, dt=1.0)

        _, _, theta = ekf.get_state()
        assert theta == pytest.approx(np.pi/2, abs=1e-6)

    def test_motion_at_angle(self):
        """
        Robot at theta=pi/2 (facing north) moving at v=1 for dt=1s.
        Should move north: y increases by 1, x unchanged.
        """
        ekf = make_ekf(x0=[0.0, 0.0, np.pi/2])
        ekf.predict(v=1.0, omega=0.0, dt=1.0)

        x, y, _ = ekf.get_state()
        assert x == pytest.approx(0.0, abs=1e-6)
        assert y == pytest.approx(1.0, abs=1e-6)

    def test_multiple_steps_accumulate(self):
        """
        10 steps of v=1, omega=0, dt=0.1 should give x≈1.0.
        Tests that predictions accumulate correctly.
        """
        ekf = make_ekf(x0=[0.0, 0.0, 0.0])
        for _ in range(10):
            ekf.predict(v=1.0, omega=0.0, dt=0.1)

        x, y, _ = ekf.get_state()
        assert x == pytest.approx(1.0, abs=1e-4)
        assert y == pytest.approx(0.0, abs=1e-4)


# ── Test 3: Predict step — covariance growth ──────────────────────────────────
class TestEKFCovarianceGrowth:

    def test_covariance_grows_after_predict(self):
        """
        Without a GPS update, covariance (uncertainty) must grow.
        This is fundamental to the Kalman Filter — dead reckoning adds uncertainty.
        """
        ekf    = make_ekf()
        P_before = ekf.get_covariance().copy()
        ekf.predict(v=1.0, omega=0.0, dt=0.1)
        P_after  = ekf.get_covariance()

        # Position variances P[0,0] and P[1,1] must be larger
        assert P_after[0, 0] > P_before[0, 0], "X variance should grow after predict"
        assert P_after[1, 1] > P_before[1, 1], "Y variance should grow after predict"

    def test_covariance_grows_more_with_more_steps(self):
        """
        10 predict steps should produce larger uncertainty than 1 step.
        Models GPS dropout drift accumulation.
        """
        ekf1 = make_ekf()
        ekf1.predict(v=1.0, omega=0.0, dt=0.1)
        P_one_step = ekf1.get_covariance()[0, 0]

        ekf2 = make_ekf()
        for _ in range(10):
            ekf2.predict(v=1.0, omega=0.0, dt=0.1)
        P_ten_steps = ekf2.get_covariance()[0, 0]

        assert P_ten_steps > P_one_step


# ── Test 4: GPS update — state correction ─────────────────────────────────────
class TestEKFGPSUpdate:

    def test_gps_pulls_estimate_toward_measurement(self):
        """
        EKF estimate is at (0,0). GPS says (2,2).
        After update, estimate should be somewhere between (0,0) and (2,2).
        """
        ekf = make_ekf(x0=[0.0, 0.0, 0.0])
        ekf.update_gps(2.0, 2.0)

        x, y, _ = ekf.get_state()
        # Estimate should have moved toward GPS reading
        assert x > 0.0, "X should move toward GPS measurement"
        assert y > 0.0, "Y should move toward GPS measurement"
        # But not overshoot the GPS measurement
        assert x <= 2.0, "X should not overshoot GPS measurement"
        assert y <= 2.0, "Y should not overshoot GPS measurement"

    def test_gps_perfect_match_no_change(self):
        """
        If GPS measurement exactly matches current estimate,
        the state should not change (innovation = 0).
        """
        ekf = make_ekf(x0=[3.0, 4.0, 0.5])
        x_before, y_before, _ = ekf.get_state()

        ekf.update_gps(3.0, 4.0)   # GPS exactly matches estimate

        x_after, y_after, _ = ekf.get_state()
        assert x_after == pytest.approx(x_before, abs=1e-6)
        assert y_after == pytest.approx(y_before, abs=1e-6)

    def test_theta_unchanged_by_gps(self):
        """
        GPS only measures x and y. Heading (theta) should not be
        changed by a GPS update — H matrix has no theta column.
        """
        ekf = make_ekf(x0=[0.0, 0.0, 1.2])
        ekf.update_gps(5.0, 5.0)

        _, _, theta = ekf.get_state()
        assert theta == pytest.approx(1.2, abs=1e-6)


# ── Test 5: GPS update — covariance shrinkage ─────────────────────────────────
class TestEKFCovarianceShrinkage:

    def test_covariance_shrinks_after_gps_update(self):
        """
        After a GPS update, position uncertainty must decrease.
        This is the fundamental correction behavior of the Kalman Filter.
        """
        ekf = make_ekf()
        # First inflate uncertainty with several predict steps
        for _ in range(20):
            ekf.predict(v=1.0, omega=0.0, dt=0.1)

        P_before = ekf.get_covariance().copy()
        ekf.update_gps(2.0, 0.0)
        P_after  = ekf.get_covariance()

        assert P_after[0, 0] < P_before[0, 0], "X variance must shrink after GPS"
        assert P_after[1, 1] < P_before[1, 1], "Y variance must shrink after GPS"

    def test_covariance_stays_positive_definite(self):
        """
        Covariance matrix must always have positive diagonal entries.
        Negative variance = numerical instability = broken filter.
        """
        ekf = make_ekf()
        for _ in range(5):
            ekf.predict(v=1.0, omega=0.1, dt=0.1)
            ekf.update_gps(
                np.random.uniform(-5, 5),
                np.random.uniform(-5, 5)
            )

        P = ekf.get_covariance()
        assert P[0, 0] > 0, "P[0,0] (x variance) must be positive"
        assert P[1, 1] > 0, "P[1,1] (y variance) must be positive"
        assert P[2, 2] > 0, "P[2,2] (theta variance) must be positive"