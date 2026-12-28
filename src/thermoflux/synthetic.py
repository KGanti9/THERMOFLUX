"""Synthetic recordings for testing the analysis. NOT measurements.

The temperatures come from the exact solution in reference.py, not from the
solver that is used for fitting. Fitting a model to its own output would hide
numerical errors.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .config import Run
from .recording import Recording
from .reference import ExactStack, invert_laplace

Response = Callable[[complex], complex]


def first_order(tau: float) -> Response:
    """The sensor model that the analysis assumes."""
    return lambda s: 1 / (1 + tau * s)


def diffusive_core(mean_lag: float) -> Response:
    """A rod whose centre is read while heat soaks in from its surface.

    The centre responds as 1/I0(sqrt(4 mean_lag s)): nothing at first, then a
    catch-up. The mean lag equals the first-order one, but the shape differs.
    """
    from scipy.special import iv
    return lambda s: 1 / iv(0, np.sqrt(4 * mean_lag * s))


def two_paths(mean_lag: float, quick: float, share: float) -> Response:
    """A `share` of the signal arrives with a short lag, the rest much later."""
    late = (mean_lag - share * quick) / (1 - share)
    return lambda s: share / (1 + quick * s) + (1 - share) / (1 + late * s)


@dataclass(frozen=True)
class Probe:
    """A synthetic sensor: where it is, how it responds, and how it misreads."""

    layer: str
    depth: float
    response: Response
    gain: float = 1.0
    offset: float = 0.0


def exact_recording(run: Run, probes: dict[str, Probe], t_end: float, interval: float = 1.0,
                    before: float = 10.0) -> Recording:
    """Noise-free readings, sampled from `before` seconds ahead of contact (t = 0).

    The stack starts at ambient except for the source block.
    """
    case = run.case
    st, Ta = case.stack, case.ambient
    start = {n: T - Ta for n, T in case.initial.items()}
    exact = ExactStack(
        [(l.material.conductivity, l.material.heat_capacity, l.thickness, start[l.name])
         for l in st.layers],
        list(st.contact_resistance), case.side_h * st.perimeter / st.area,
        ("convection", case.top.h), case.bottom.h)
    times = np.arange(-before, t_end + interval / 2, interval)
    after = times > 0
    channels = {}
    for name, p in probes.items():
        i = st.index(p.layer)
        if start[p.layer] != 0:
            raise ValueError("synthetic probes must sit in a layer that starts at ambient")
        F = lambda s: exact.transform(s, i, p.depth) * p.response(s)
        rise = np.zeros(times.size)
        rise[after] = invert_laplace(F, times[after])
        channels[name] = Ta + p.gain * rise + p.offset
    return Recording(times, channels, synthetic=True)


def with_noise(clean: Recording, sigma: float, rng: np.random.Generator) -> Recording:
    """Independent Gaussian noise on every channel."""
    return Recording(clean.times, {
        n: v + rng.normal(0, sigma, v.size) for n, v in clean.channels.items()}, clean.synthetic)
