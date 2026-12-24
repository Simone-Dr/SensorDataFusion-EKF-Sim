# src/sefu/core/state.py
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.floating]  # convenience alias for local use

@dataclass(frozen=True)
class KinematicState:
    """Full kinematic snapshot at time t (SI units: meters, seconds)."""
    t: float                 # time [s]
    r: Vector                # position [m], shape (3,)
    v: Vector                # velocity [m/s], shape (3,)
    a: Vector                # acceleration [m/s^2], shape (3,)

def norm(x: Vector) -> float:
    return float(np.linalg.norm(x))

__all__ = ["KinematicState", "norm", "Vector"]