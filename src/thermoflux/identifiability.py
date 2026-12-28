"""Which inputs can the data tell apart?

Everything here starts from the sensitivity matrix: how much each reading moves,
in units of its noise, when one input changes by a stated amount. Two inputs whose
columns have the same shape cannot be separated, however good the fit looks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .driven_model import DrivenModel, Inputs
from .estimation import POSITIVE, fit, jacobian
from .recording import Recording


@dataclass(frozen=True)
class Identifiability:
    names: tuple[str, ...]
    peak_effect: dict[str, float]  # K, for a 10% change (POSITIVE) or one unit
    standard_error: dict[str, float]  # relative for POSITIVE names, else absolute
    alone: dict[str, float]  # the same if every other input were known exactly
    correlation: np.ndarray
    condition: float  # of the matrix with columns scaled to equal length


def analyse(sensitivity: np.ndarray, names, sigma: float) -> Identifiability:
    """sensitivity: d(reading)/d(input) in K, one column per input."""
    names = tuple(names)
    length = np.linalg.norm(sensitivity, axis=0)
    if (length == 0).any():
        dead = [n for n, l in zip(names, length) if l == 0]
        raise ValueError(f"the readings do not depend on {dead}")
    unit = sensitivity / length
    spread = np.linalg.svd(unit, compute_uv=False)
    # Pseudo-inverse is avoided on purpose: a singular case should give huge
    # standard errors, not small ones.
    inverse = np.linalg.inv(unit.T @ unit)
    se_unit = np.sqrt(np.diag(inverse))
    peak = np.abs(sensitivity).max(axis=0)
    return Identifiability(
        names,
        {n: float(p * (0.1 if n in POSITIVE else 1.0)) for n, p in zip(names, peak)},
        dict(zip(names, sigma * se_unit / length)),
        dict(zip(names, sigma / length)),
        inverse / np.outer(se_unit, se_unit),
        float(spread[0] / spread[-1]),
    )


def profile(model: DrivenModel, data: Recording, best: Inputs, name: str, values,
            others: tuple[str, ...]) -> np.ndarray:
    """Best achievable RMSE with `name` held at each value and `others` refitted.

    A flat curve means the data do not determine `name`, whatever a single fit says.
    """
    from dataclasses import replace
    out = []
    for v in values:
        f = fit(lambda x: model.residual(data, x), replace(best, **{name: v}), others)
        out.append(f.rmse)
    return np.array(out)


__all__ = ["Identifiability", "analyse", "jacobian", "profile"]
