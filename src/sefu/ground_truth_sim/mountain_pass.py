# src/sefu/ground_truth_sim/mountain_pass.py
from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass
from typing import Iterable, List, Tuple

from sefu.core.state import KinematicState, norm

Vector = NDArray[np.floating]

_KMH_TO_MS = 1000.0 / 3600.0
_KM_TO_M = 1000.0

@dataclass
class MountainPassParams:
    v_kmh: float = 20.0   # speed along x [km/h]
    ax_km: float = 10.0   # x-extent to traverse [km]
    ay_km: float = 1.0    # y amplitude [km]
    az_km: float = 1.0    # z amplitude [km]

class MountainPass:
    """
    r(t) = [ x(t),                     y(t),                          z(t) ]
         = [ v t, ay sin((4π v / ax) t), az sin((π v / ax) t) ]

    with t ∈ [0, ax / v]. All internal units are SI (meters, seconds).
    """
    def __init__(self, p: MountainPassParams = MountainPassParams()):
        self.v: float  = p.v_kmh * _KMH_TO_MS
        self.ax: float = p.ax_km * _KM_TO_M
        self.ay: float = p.ay_km * _KM_TO_M
        self.az: float = p.az_km * _KM_TO_M

        self.omega_y: float = 4.0 * np.pi * self.v / self.ax
        self.omega_z: float = 1.0 * np.pi * self.v / self.ax

        self.t0: float = 0.0
        self.t1: float = self.ax / self.v  # seconds

    def r(self, t: float) -> Vector:
        return np.array([
            self.v * t,
            self.ay * np.sin(self.omega_y * t),
            self.az * np.sin(self.omega_z * t),
        ], dtype=float)

    def v_vec(self, t: float) -> Vector:
        return np.array([
            self.v,
            self.ay * self.omega_y * np.cos(self.omega_y * t),
            self.az * self.omega_z * np.cos(self.omega_z * t),
        ], dtype=float)

    def a_vec(self, t: float) -> Vector:
        return np.array([
            0.0,
            -self.ay * self.omega_y**2 * np.sin(self.omega_y * t),
            -self.az * self.omega_z**2 * np.sin(self.omega_z * t),
        ], dtype=float)

    def state(self, t: float) -> KinematicState:
        """Return full kinematic state at time t."""
        return KinematicState(t=t, r=self.r(t), v=self.v_vec(t), a=self.a_vec(t))

    def sample_uniform(self, steps: int) -> List[KinematicState]:
        """Uniformly sample the full pass from t0..t1 (inclusive)."""
        ts = np.linspace(self.t0, self.t1, steps)
        return [self.state(float(t)) for t in ts]

    def magnitudes(self, states: Iterable[KinematicState]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute |ṙ|, |r̈|"""
        v_mag = np.array([norm(s.v) for s in states])
        a_mag = np.array([norm(s.a) for s in states])
        eps = 1e-12
        tang_acc = np.array([
            float(np.dot(s.a, s.v) / v if v > eps else 0.0)
            for s, v in zip(states, v_mag)
        ])

        return v_mag, a_mag, tang_acc

    def reset(self, t: float | None = None) -> None:
        """Reset internal cursor to t0 (or to a given time, clamped to [t0, t1])."""
        self._t: float = float(np.clip(self.t0 if t is None else t, self.t0, self.t1))

    @property
    def t(self) -> float:
        """Current internal time cursor."""
        return getattr(self, "_t", self.t0)

    def done(self) -> bool:
        """Cursor has reached the end of the pass."""
        return self.t >= self.t1

    def step(self, dt: float, *, clamp: bool = True) -> KinematicState:
        """
        Advance the cursor by dt and return the new state.

        If clamp=True (default), time is clamped to [t0, t1].
        If clamp=False, time wraps into [t0, t1).
        """
        if clamp:
            self._t = float(np.clip(self.t + dt, self.t0, self.t1))
        else:
            T = self.t1 - self.t0
            self._t = ((self.t + dt) - self.t0) % T + self.t0
        return self.state(self.t)

    def iter_steps(self, dt: float, *, start: float | None = None,
                include_start: bool = True) -> Iterable[KinematicState]:
        """Yield states in fixed dt steps until t1 (inclusive)."""
        self.reset(start)
        if include_start:
            yield self.state(self.t)
        while self.t < self.t1:
            yield self.step(dt)
