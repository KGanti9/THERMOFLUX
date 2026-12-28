"""Weighted least squares, with standard errors and the checks that go with them."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from .driven_model import DrivenModel, Inputs
from .recording import Recording
from .sensors import first_order_lag

# These must stay positive, so the fit works on their logarithm.
POSITIVE = {"R", "h_loss", "gain", "scale_k_block", "scale_c_block", "scale_k_layer", "scale_c_layer"}


# Search limits, wide enough that reaching one means the fit has gone wrong.
LIMITS = {"R": (1e-7, 1e-1), "h_loss": (1e-3, 1e3), "lag_difference": (-60.0, 60.0)}


@dataclass(frozen=True)
class Fit:
    names: tuple[str, ...]
    inputs: Inputs  # everything, with the fitted values filled in
    standard_error: dict[str, float]  # from random noise ONLY; relative for POSITIVE names
    correlation: np.ndarray
    rmse: float  # K
    residual: np.ndarray  # predicted minus recorded, K
    autocorrelation: float  # of neighbouring residuals; near 0 if only noise is left
    at_limit: tuple[str, ...]  # inputs that ran into LIMITS: do not trust this fit

    def __getitem__(self, name: str) -> float:
        return getattr(self.inputs, name)


def pack(x: Inputs, names) -> np.ndarray:
    return np.array([np.log(getattr(x, n)) if n in POSITIVE else getattr(x, n) for n in names])


def unpack(v, x: Inputs, names) -> Inputs:
    return replace(x, **{n: float(np.exp(a)) if n in POSITIVE else float(a) for n, a in zip(names, v)})


STEP = {"lag_difference": 0.02, "offset": 0.01, "warm_start": 0.01, "ambient_shift": 0.01,
        "scan_delay": 0.02, "depth_shift_in": 1e-4, "depth_shift_out": 1e-4}


def jacobian(residual: Callable[[Inputs], np.ndarray], x: Inputs, names) -> np.ndarray:
    """Central differences. For POSITIVE names the derivative is per unit of ln(value)."""
    v = pack(x, names)
    columns = []
    for i, n in enumerate(names):
        step = np.zeros(v.size)
        step[i] = STEP.get(n, 1e-2)
        columns.append((residual(unpack(v + step, x, names)) - residual(unpack(v - step, x, names)))
                       / (2 * step[i]))
    return np.column_stack(columns)


def fit(
    residual: Callable[[Inputs], np.ndarray], start: Inputs, names: tuple[str, ...],
    skip: np.ndarray | None = None,
) -> Fit:
    """Fit the named inputs; all others stay at their value in `start`.

    `skip` marks samples to leave out. Standard errors assume independent noise of
    constant size and that every input held fixed is exactly right. Both are
    optimistic: see uncertainty.py for the rest of the budget.
    """
    names = tuple(names)
    keep = slice(None) if skip is None else ~skip
    f = lambda x: residual(x)[keep]
    limits = np.array([LIMITS.get(n, (1e-3, 1e3) if n in POSITIVE else (-np.inf, np.inf))
                       for n in names]).T
    logs = [n in POSITIVE for n in names]
    limits[:, logs] = np.log(limits[:, logs])
    found = least_squares(
        lambda v: f(unpack(v, start, names)), pack(start, names), bounds=limits,
        jac=lambda v: jacobian(f, unpack(v, start, names), names),
        x_scale="jac", xtol=1e-6, ftol=1e-10, max_nfev=50,
    )
    if not found.success:
        raise RuntimeError(f"fit did not converge: {found.message}")
    x = unpack(found.x, start, names)
    r, J = found.fun, found.jac
    if np.linalg.matrix_rank(J / np.linalg.norm(J, axis=0), tol=1e-8) < len(names):
        raise RuntimeError(f"{names} cannot be told apart with these data")
    covariance = np.linalg.inv(J.T @ J) * (r @ r) / (r.size - len(names))
    se = np.sqrt(np.diag(covariance))
    centred = r - r.mean()
    return Fit(names, x, dict(zip(names, se)), covariance / np.outer(se, se),
               float(np.sqrt(np.mean(r**2))), r,
               float(centred[1:] @ centred[:-1] / (centred @ centred)),
               tuple(n for n, v, (lo, hi) in zip(names, found.x, limits.T)
                     if min(v - lo, hi - v) < 1e-3))


def fit_run(model: DrivenModel, data: Recording, start: Inputs,
            names: tuple[str, ...] = ("R", "h_loss")) -> Fit:
    """The project's primary fit: R and the loss coefficient from one run."""
    return fit(lambda x: model.residual(data, x), start, names)


def fit_lag_difference(times, fast, slow) -> tuple[float, float, float]:
    """Lag of a slow sensor relative to a fast one beside it.

    Finds d such that the fast reading, passed through a first-order lag d, matches
    the slow one. No heat-transfer model is involved. Returns (d, standard error
    from noise, RMSE). An RMSE well above the noise means the difference between
    the sensors is not a first-order lag.
    """
    times, fast, slow = (np.asarray(a, float) for a in (times, fast, slow))
    r = lambda d: first_order_lag(times, fast, d) - slow
    found = least_squares(lambda v: r(np.exp(v[0])), [np.log(2.0)], diff_step=1e-4)
    d = float(np.exp(found.x[0]))
    slope = (r(d * 1.01) - r(d * 0.99)) / (0.02 * d)
    rmse = float(np.sqrt(np.mean(found.fun**2)))
    return d, rmse / float(np.linalg.norm(slope)), rmse

