# src/sefu/filters/kalman.py
import numpy as np
from numpy.typing import NDArray
from sefu.filters.white_accel import WhiteAccelerationModel
from sefu.core.interfaces import Matrix
from sefu.measurements.radar import Sensor

Vector = NDArray[np.floating]

class KalmanFilter:

    def __init__(
        self,
        x0: Vector,
        P0: NDArray[np.floating],
        _dt: float,
        sigma: float = 0.1,
    ):
        self.model = WhiteAccelerationModel(dim=3, sigma=sigma)
        self.x = x0.astype(float)
        self.dt = _dt
        n = self.model.n 
        self.F: Matrix = np.eye(n)
        self.D: Matrix = np.zeros((n, n))
        self.H: Matrix = np.zeros((2, n))  
        self.R: Matrix = np.eye(2)
        self.P = P0.astype(float)


    def predict(self, dt: float) -> None:
        self.F = self.model.F(dt)
        self.D = self.model.D(dt)
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.D


    def filter(self, z: Vector, R: Matrix) -> None:
        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ], dtype=float)
        self.R = R
        y = z - self.H @ self.x  # innovation
        S = self.H @ self.P @ self.H.T + self.R  # innovation covariance
        W = self.P @ self.H.T @ np.linalg.inv(S)  # Kalman gain
        self.x = self.x + W @ y
        self.P = self.P - W @ S @ W.T

    def update_radar(self, z: Vector, sensor: Sensor) -> None:
        """
        EKF update for 2D radar measurement z = [rho, phi].
        """
        dx = self.x[0] - sensor.xs_m
        dy = self.x[1] - sensor.ys_m
        dz = self.x[2] - sensor.zs_m

        eps = 1e-12

        rho = float(np.sqrt(max(dx**2 + dy**2 + dz**2 - sensor.zs_m**2, 0.0)))
        phi = float(np.arctan2(dy, dx))

        H = np.zeros((2, self.model.n), dtype=float)

        rho_safe = max(rho, eps)
        H[0, 0] = dx / rho_safe
        H[0, 1] = dy / rho_safe
        H[0, 2] = dz / rho_safe      

        denom_xy = max(dx**2 + dy**2, eps)
        H[1, 0] = -dy / denom_xy
        H[1, 1] =  dx / denom_xy
        y = z - np.array([rho, phi], dtype=float)
        y[1] = (y[1] + np.pi) % (2.0 * np.pi) - np.pi # wraps angle to (-π, π)

        R = sensor.R
        S = H @ self.P @ H.T + R  # innovation covariance
        W = self.P @ H.T @ np.linalg.inv(S)  # Kalman gain
        self.x = self.x + W @ y
        self.P = self.P - W @ S @ W.T



    def retrodict(self, history):
        """
        RTS smoother (fixed-interval) using stored forward-pass history.
        """
        x_filt = history.get("x_filt", [])
        P_filt = history.get("P_filt", [])
        x_pred = history.get("x_pred", [])
        P_pred = history.get("P_pred", [])
        F_hist = history.get("F", [])

        n = len(x_filt)
        if n == 0:
            return []

        x_smooth = [xf.copy() for xf in x_filt]
        P_smooth = [Pf.copy() for Pf in P_filt]

        for l in range(n - 2, -1, -1):
            if P_pred[l + 1] is None:
                continue
            Wl = P_filt[l] @ F_hist[l].T @ np.linalg.inv(P_pred[l + 1])
            x_smooth[l] = x_filt[l] + Wl @ (x_smooth[l + 1] - x_pred[l + 1])
            P_smooth[l] = P_filt[l] + Wl @ (P_smooth[l + 1] - P_pred[l + 1]) @ Wl.T

        return x_smooth, P_smooth


    def get_state(self) -> Vector:
        return self.x
