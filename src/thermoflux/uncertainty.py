"""How far wrong could the fitted value be, and why?

The fit's own standard error covers random noise only. Everything held fixed
during the fit (properties, sensor positions, offsets) is also uncertain, and an
error there moves the answer. To first order, an error e in a fixed input moves the
fitted inputs by

    shift = - (J'J)^-1 J' j e

J: sensitivity of the readings to the fitted inputs; j: to the fixed input.
Independent sources are then added in quadrature.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .driven_model import Inputs
from .estimation import jacobian


def shift_per_unit(
    residual: Callable[[Inputs], np.ndarray], x: Inputs, fitted: tuple[str, ...],
    fixed: tuple[str, ...],
) -> np.ndarray:
    """Change in each fitted input (rows) per unit error in each fixed one (columns).

    Units follow estimation.jacobian: relative for inputs that must be positive.
    """
    J, j = jacobian(residual, x, fitted), jacobian(residual, x, fixed)
    return -np.linalg.solve(J.T @ J, J.T @ j)


def budget(
    residual: Callable[[Inputs], np.ndarray], x: Inputs, fitted: tuple[str, ...],
    standard_uncertainty: dict[str, float], noise: float, of: str = "R",
) -> dict[str, float]:
    """Standard uncertainty of one fitted input, by source, plus the total.

    `noise` is the standard deviation of independent noise on the output sensor.
    Noise on the driving sensor is not included; the Monte Carlo check covers it.
    """
    row = fitted.index(of)
    fixed = tuple(standard_uncertainty)
    move = shift_per_unit(residual, x, fitted, fixed)[row]
    out = {n: abs(float(m)) * standard_uncertainty[n] for n, m in zip(fixed, move)}
    J = jacobian(residual, x, fitted)
    out["noise"] = noise * float(np.sqrt(np.linalg.inv(J.T @ J)[row, row]))
    out["total"] = float(np.sqrt(sum(v**2 for v in out.values())))
    return out
