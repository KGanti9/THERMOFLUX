"""Sensors: where they sit and how slowly they respond."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .solver import Case, Solution, simulate


@dataclass(frozen=True)
class Sensor:
    """A sensor `depth` metres below the top of a named layer.

    Naming the layer removes any doubt about which side of a contact it is on.
    """

    name: str
    layer: str
    depth: float
    time_constant: float = 0.0  # s

    def __post_init__(self) -> None:
        if not (np.isfinite(self.time_constant) and self.time_constant >= 0):
            raise ValueError(f"sensor '{self.name}': time constant must not be negative")

    def read(self, solution: Solution) -> np.ndarray:
        """What the sensor would show at solution.times."""
        local = solution.temperature(self.layer, self.depth)
        return first_order_lag(solution.times, local, self.time_constant)


def first_order_lag(times, local, tau: float, start: float | None = None) -> np.ndarray:
    """Solve tau dTm/dt + Tm = T_local(t).

    T_local is taken as straight lines between samples, for which each step has
    an exact answer. It is therefore stable for any step, including tau << dt.
    The sensor starts in equilibrium unless `start` is given.

    Two assumptions to test on the real sensors: the response is first order, and
    the sensor draws no heat from the block.
    """
    times, local = np.asarray(times, float), np.asarray(local, float)
    if tau < 0:
        raise ValueError("time constant must not be negative")
    if tau == 0:
        return local.copy()
    dt = np.diff(times)
    decay = np.exp(-dt / tau)
    slope = np.diff(local) / dt
    reading = np.empty_like(local)
    reading[0] = local[0] if start is None else start
    for n in range(dt.size):
        # On a ramp the reading settles to (T_local - tau*slope).
        settled_now = local[n] - tau * slope[n]
        settled_next = local[n + 1] - tau * slope[n]
        reading[n + 1] = settled_next + (reading[n] - settled_now) * decay[n]
    return reading


def estimate_numerical_error(
    case: Case, sensors: list[Sensor], t_end: float, dt: float
) -> dict[str, float]:
    """Largest numerical error expected at each sensor, in K.

    Repeats the run with twice the cells and half the step. For a second-order
    method the remaining error in the original run is 4/3 of the difference.
    It covers discretisation only, not whether the physical model is right.
    """
    coarse = simulate(case, t_end, dt)
    fine = simulate(replace(case, stack=case.stack.refined(2)), t_end, dt / 2)
    return {
        s.name: 4 / 3 * float(np.abs(s.read(coarse) - s.read(fine)[::2]).max())
        for s in sensors
    }
