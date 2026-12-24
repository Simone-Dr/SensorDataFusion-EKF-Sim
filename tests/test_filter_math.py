import numpy as np
from numpy.testing import assert_allclose

from sefu.filters.kalman import KalmanFilter
from sefu.filters.white_accel import WhiteAccelerationModel
from sefu.measurements.radar import Sensor


def test_white_acceleration_transition_and_covariance():
    model = WhiteAccelerationModel(dim=1, sigma=0.5)

    assert_allclose(model.F(2.0) @ [3.0, 4.0], [11.0, 4.0])
    assert_allclose(model.D(2.0), [[1.0, 1.0], [1.0, 1.0]])


def test_cartesian_update_with_equal_prior_and_measurement_variance():
    kf = KalmanFilter(np.zeros(6), np.eye(6), 1.0)

    kf.filter(np.array([4.0, -2.0]), np.eye(2))

    assert_allclose(kf.x, [2.0, -1.0, 0.0, 0.0, 0.0, 0.0])
    assert_allclose(kf.P, np.diag([0.5, 0.5, 1.0, 1.0, 1.0, 1.0]))


def test_radar_update_wraps_azimuth_innovation():
    sensor = Sensor(0.0, 0.0, 0.0, sigma_r=1.0, sigma_phi_deg=1.0)
    kf = KalmanFilter(np.array([-10.0, 0.0, 0.0, 0.0, 0.0, 0.0]), np.eye(6), 1.0)
    angle = np.deg2rad(1.0)

    kf.update_radar(np.array([10.0, -np.pi + angle]), sensor)

    expected_y = -0.1 * angle / (0.01 + angle**2)
    assert_allclose(kf.x, [-10.0, expected_y, 0.0, 0.0, 0.0, 0.0])
