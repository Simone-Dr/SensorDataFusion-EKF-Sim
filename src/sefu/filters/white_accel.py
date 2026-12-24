# src/sefu/filters/white_accel.py
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from numpy.typing import NDArray

from sefu.core.interfaces import Filter, Vector, Matrix


@dataclass(frozen=True)
class WhiteAccelerationModel:
    dim: int               # spatial dimension 
    sigma: float           # std-dev of (white) acceleration noise [m/s^2]

    @property
    def n(self) -> int:
        """Total state dimension (position + velocity)."""
        return 2 * self.dim

    def F(self, dt: float) -> Matrix:
        I = np.eye(self.dim, dtype=float)
        Z = np.zeros_like(I)
        F = np.block([
            [I,        dt * I],
            [Z,        I     ],
        ])
        return F

    def D(self, dt: float) -> Matrix:
        I = np.eye(self.dim, dtype=float)
        dt2 = dt **2
        dt3 = dt **3
        dt4 = dt **4

        q11 = 0.25 * dt4 * I
        q12 = 0.5  * dt3 * I
        q22 = dt2 * I

        D = self.sigma ** 2 * np.block([
            [q11, q12],
            [q12, q22],
        ])
        return D