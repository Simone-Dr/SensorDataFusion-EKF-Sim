# src/sefu/core/interfaces.py
from __future__ import annotations

from typing import Protocol, runtime_checkable, Iterable
import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.floating]   # shape: (n,) or (n, 1)
Matrix = NDArray[np.floating]   # shape: (n, n)


@runtime_checkable
class Filter(Protocol):
    """
    Minimal interface for forward/backward filters.

    Implementations should maintain internal state (mean & covariance)
    and support:
      - predict:    propagate state forward by dt
      - update:     incorporate a measurement z
      - retrodict:  backward pass 

    """
    def predict(self, dt: float) -> None:
        """Propagate the state forward by a time step `dt` (seconds)."""

    def filter(self, z: Vector) -> None:
        """Update the state estimate using measurement vector `z`."""

    def retrodict(self, history: Iterable[object]) -> None:
        """
        Optional backward pass (smoothing/retrodiction).
        `history` can be any iterable the filter knows how to consume
        (e.g., stored priors/posteriors, gains, measurements).
        Implementations may no-op if smoothing is not supported.
        """

__all__ = [
    "Vector",
    "Matrix",
    "Filter",
]
