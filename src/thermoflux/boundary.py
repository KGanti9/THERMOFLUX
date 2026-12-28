"""Boundary conditions for the top and bottom faces, and time histories."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


class History:
    """A recorded signal, joined by straight lines between samples.

    Asking for a time outside the record is an error. Silently holding the last
    value would hide a run that is longer than its data.
    """

    def __init__(self, times, values):
        self.times = np.asarray(times, float)
        self.values = np.asarray(values, float)
        if self.times.ndim != 1 or self.times.shape != self.values.shape or self.times.size < 2:
            raise ValueError("a history needs two equal-length lists of at least 2 samples")
        if not (np.isfinite(self.times).all() and np.isfinite(self.values).all()):
            raise ValueError("history contains missing or non-finite values")
        if not (np.diff(self.times) > 0).all():
            raise ValueError("history times must strictly increase")

    def __call__(self, t):
        slack = 1e-9 * (self.times[-1] - self.times[0])
        for limit in (np.min(t), np.max(t)):
            if limit < self.times[0] - slack or limit > self.times[-1] + slack:
                raise ValueError(
                    f"time {limit:g} s is outside the record "
                    f"({self.times[0]:g} to {self.times[-1]:g} s)"
                )
        return np.interp(t, self.times, self.values)


Signal = float | Callable[[float], float]


def values_at(signal: Signal, times: np.ndarray) -> np.ndarray:
    """Evaluate a constant, a History or any function of time at many times."""
    if isinstance(signal, History):
        return signal(times)
    if callable(signal):
        return np.array([float(signal(t)) for t in times.ravel()]).reshape(times.shape)
    return np.full(times.shape, float(signal))


@dataclass(frozen=True)
class FixedTemperature:
    """The face temperature is known (constant or a function of time), deg C."""

    temperature: Signal


@dataclass(frozen=True)
class HeatFlux:
    """Known heat flux INTO the stack, W/m2. Zero means perfectly insulated."""

    flux: Signal = 0.0


@dataclass(frozen=True)
class Convection:
    """Heat exchange h*(T_surroundings - T_face) into the stack."""

    h: float  # W/(m2 K)
    surroundings: Signal  # deg C

    def __post_init__(self) -> None:
        if not (np.isfinite(self.h) and self.h >= 0):
            raise ValueError("h must be finite and not negative")


Boundary = FixedTemperature | HeatFlux | Convection
