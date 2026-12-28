"""The project's main test: predict the error a slow sensor causes in another stack.

1. On bare aluminium, compare a slow sensor with the fast one beside it. This gives
   their difference in lag, d (estimation.fit_lag_difference).
2. For a different stack, compute what ignoring d would do to the fitted contact
   resistance. This is done before that stack's data are opened.
3. Fit the new stack twice, with a fast-fast and a fast-slow sensor pair, and
   compare the change in R with the prediction.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .config import Run
from .driven_model import DrivenModel, Inputs
from .estimation import fit_run
from .recording import Recording
from .sensors import first_order_lag
from .solver import simulate


def with_contact_resistance(run: Run, driver: str, R: float) -> Run:
    """The same case with every contact below the driving sensor set to R."""
    stack = run.case.stack
    first = stack.index({s.name: s for s in run.sensors}[driver].layer)
    new = tuple(r if i < first else R for i, r in enumerate(stack.contact_resistance))
    return replace(run, case=replace(run.case, stack=replace(stack, contact_resistance=new)))


def predict_change(run: Run, driver: str, output: str, R: float, lag_difference: float,
                   interval: float = 1.0) -> float:
    """Predicted R(lag ignored) - R(true), m2 K/W, from the full three-block model.

    lag_difference is the output sensor's lag minus the driving sensor's.
    """
    run = with_contact_resistance(run, driver, R)
    by_name = {s.name: s for s in run.sensors}
    full = simulate(run.case, run.t_end, run.dt)
    readings = {}
    for name, extra in ((driver, max(-lag_difference, 0.0)), (output, max(lag_difference, 0.0))):
        s = by_name[name]
        readings[name] = first_order_lag(full.times, full.temperature(s.layer, s.depth), extra)
    times = np.arange(0, run.t_end + interval / 2, interval)
    data = Recording(times, {n: np.interp(times, full.times, v) for n, v in readings.items()}, True)
    model = DrivenModel(run, driver, output)
    return fit_run(model, data, Inputs(R=R, h_loss=run.case.bottom.h))["R"] - R


def delays(run: Run, driver: str, output: str, R: float) -> tuple[float, float, float]:
    """(heat capacity below the contacts, contact delay, whole delay) between two sensors.

    For an insulated stack, the mean time by which the output lags the driver is the
    sum of (thermal resistance) x (heat capacity below it) along the way. The first
    number is the sum of capacities, J/(m2 K), over the contacts; times R it gives
    the second, in s. The third adds conduction through the layers.
    """
    run = with_contact_resistance(run, driver, R)
    st = run.case.stack
    by_name = {s.name: s for s in run.sensors}
    a, b = by_name[driver], by_name[output]
    xa = st.faces[st.index(a.layer)] + a.depth
    xb = st.faces[st.index(b.layer)] + b.depth
    faces, end = st.faces, st.faces[-1]

    def capacity_below(x: float) -> float:
        return sum(l.material.heat_capacity * max(0.0, bottom - max(x, top))
                   for l, top, bottom in zip(st.layers, faces, faces[1:]))

    contact_capacity = sum(capacity_below(x) for x in faces[1:-1] if xa < x < xb)
    conduction = 0.0
    for l, top, bottom in zip(st.layers, faces, faces[1:]):
        lo, hi = max(xa, top), min(xb, bottom)
        if hi > lo:  # capacity falls linearly across a layer, so the average is exact
            conduction += (hi - lo) / l.material.conductivity * (
                capacity_below(lo) + capacity_below(hi)) / 2
    return contact_capacity, contact_capacity * R, contact_capacity * R + conduction


def ratio_change(run: Run, driver: str, output: str, lag_difference: float) -> float:
    """One-line version of predict_change: lag difference / heat capacity, m2 K/W.

    The true R is not needed. Dividing the result by R gives the relative form used in the
    design document.
    """
    return lag_difference / delays(run, driver, output, 1.0)[0]


def decide(ratio: float, standard_uncertainty: float, low: float = 0.75, high: float = 1.25) -> str:
    """The pass mark fixed on 27 December 2026, before any data."""
    lo, hi = ratio - 1.96 * standard_uncertainty, ratio + 1.96 * standard_uncertainty
    if low <= lo and hi <= high:
        return "supported"
    if hi < low or lo > high:
        return "rejected"
    return "inconclusive"
