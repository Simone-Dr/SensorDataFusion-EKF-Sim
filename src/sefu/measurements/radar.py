from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Iterable, Tuple
from numpy.typing import NDArray
from sefu.core.state import KinematicState, Vector

@dataclass
class Sensor:
    """
    Simple radar sensor: returns noisy range and azimuth.

    z = [ rho, phi ]^T  with
        rho = || (x, y) - (x_s, y_s) ||
        phi = atan2(y - y_s, x - x_s)

    Noise: N(0, diag([sigma_r^2, sigma_phi^2]))
    """
    xs_m: float
    ys_m: float
    zs_m: float
    sigma_r: float = 10.0        # [m]
    sigma_phi_deg: float = 0.1   # [deg]
    measure_every: int = 1
    rng: np.random.Generator = np.random.default_rng()

    @property
    def pos(self) -> Vector:
        return np.array([self.xs_m, self.ys_m, self.zs_m], dtype=float)

    @property
    def sigma_phi(self) -> float:
        return float(np.deg2rad(self.sigma_phi_deg))

    @property
    def R(self) -> NDArray[np.floating]:
        return np.diag([self.sigma_r**2, self.sigma_phi**2])

    def R_cartesian(self, rho: float, phi: float) -> NDArray[np.floating]:
        c, s = np.cos(phi), np.sin(phi)
        J = np.array([
            [c, -rho * s],
            [s,  rho * c],
        ], dtype=float)
        return J @ self.R @ J.T

    def h(self, r: Vector) -> Tuple[float, float]:
        d = r - self.pos
        rho = float(np.sqrt(max(d[0]**2 + d[1]**2 + d[2]**2 - self.zs_m**2, 0.0)))
        phi = float(np.arctan2(d[1], d[0]))  
        return rho, phi

    def measure(self, target: KinematicState) -> np.ndarray:
        rho, phi = self.h(target.r)
    
        z = np.array([
            rho + self.sigma_r * self.rng.normal(),
            phi + self.sigma_phi * self.rng.normal()
        ], dtype=float)
        return z

    def measure_many(self, targets: Iterable[KinematicState]) -> np.ndarray:
        zs = [self.measure(t) for t in targets]
        return np.stack(zs, axis=0)

    
