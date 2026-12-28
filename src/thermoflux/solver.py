"""Transient 1-D conduction in a layered stack.

Each layer obeys

    rho cp dT/dt = d/dx( k dT/dx ) - (h_side P / A) (T - T_ambient)

and heat crosses the contact between two layers as q = (T_above - T_below) / R.

Space: finite volumes. Every cell is a small energy balance, so heat leaving one
cell enters its neighbour exactly. That gives a set of ordinary equations

    C dT/dt = -K T + g(t)                                      (per m2 of stack)

    C  heat capacity of each cell, J/(m2 K)
    K  conductances between cells and to the outside, W/(m2 K); symmetric
    g  heat arriving from the outside, W/m2

Time: TR-BDF2 by default. documentation/method.md explains both choices.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg.lapack import dpttrf, dpttrs

from .boundary import Boundary, Convection, FixedTemperature, HeatFlux, Signal, values_at
from .stack import Mesh, Stack

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- the problem


@dataclass(frozen=True)
class Case:
    """Everything that defines the physical problem.

    initial: one temperature, a {layer name: temperature} mapping, or a function
    of position x. Temperatures are in deg C, though any offset scale works.
    """

    stack: Stack
    top: Boundary
    bottom: Boundary
    initial: float | Mapping[str, float] | Callable[[np.ndarray], np.ndarray]
    side_h: float = 0.0  # effective side-loss coefficient, W/(m2 K)
    ambient: Signal | None = None  # deg C; needed when side_h > 0

    def __post_init__(self) -> None:
        if not (np.isfinite(self.side_h) and self.side_h >= 0):
            raise ValueError("side_h must be finite and not negative")
        if self.side_h > 0 and self.ambient is None:
            raise ValueError("side loss needs an ambient temperature")
        if self.side_h > 0 and self.stack.perimeter == 0:
            raise ValueError("side loss needs the stack perimeter")

    def initial_temperatures(self, mesh: Mesh) -> np.ndarray:
        if isinstance(self.initial, Mapping):
            names = [layer.name for layer in self.stack.layers]
            if set(names) != set(self.initial):
                raise ValueError(f"initial temperatures must name exactly the layers {names}")
            T = np.array([float(self.initial[n]) for n in names])[mesh.layer]
        elif callable(self.initial):
            T = np.asarray(self.initial(mesh.centres), float) * np.ones_like(mesh.centres)
        else:
            T = np.full(mesh.centres.size, float(self.initial))
        if not np.isfinite(T).all():
            raise ValueError("initial temperatures must be finite")
        return T


# ----------------------------------------------------------- space: C, K, g(t)


@dataclass(frozen=True)
class Edge:
    """How one end face connects to its outermost cell."""

    boundary: Boundary
    half_cell: float  # resistance from the cell centre to the face, m2 K/W

    @property
    def conductance(self) -> float:
        """Between the cell centre and the outside temperature, W/(m2 K)."""
        if isinstance(self.boundary, FixedTemperature):
            return 1 / self.half_cell
        if isinstance(self.boundary, Convection):
            h = self.boundary.h
            return h / (1 + h * self.half_cell)  # film and half cell in series
        return 0.0

    def outside(self, times: np.ndarray) -> np.ndarray | None:
        """Outside temperature, or None for a flux boundary."""
        if isinstance(self.boundary, FixedTemperature):
            return values_at(self.boundary.temperature, times)
        if isinstance(self.boundary, Convection):
            return values_at(self.boundary.surroundings, times)
        return None

    def source(self, times: np.ndarray) -> np.ndarray:
        """The part of the inflow that does not depend on cell temperature."""
        if isinstance(self.boundary, HeatFlux):
            return values_at(self.boundary.flux, times)
        return self.conductance * self.outside(times)


class Discretisation:
    """The finite-volume equations C dT/dt = -K T + g(t) for one case."""

    def __init__(self, case: Case):
        self.case = case
        self.mesh = m = case.stack.mesh()
        self.capacity = m.heat_capacity * m.widths

        # Neighbouring cells: half cell + contact resistance (if any) + half cell.
        half = m.widths / (2 * m.conductivity)
        contact = np.zeros(m.centres.size - 1)
        self.interfaces = np.flatnonzero(np.diff(m.layer))  # last cell of each layer
        contact[self.interfaces] = case.stack.contact_resistance
        self.half = half
        self.link = 1 / (half[:-1] + contact + half[1:])

        self.side = case.side_h * case.stack.perimeter / case.stack.area * m.widths
        self.top = Edge(case.top, half[0])
        self.bottom = Edge(case.bottom, half[-1])

        # Conductance from each cell straight to the outside.
        self.outer = self.side.copy()
        self.top_conductance = self.top.conductance
        self.bottom_conductance = self.bottom.conductance
        self.outer[0] += self.top_conductance
        self.outer[-1] += self.bottom_conductance

        self.K_diagonal = self.outer.copy()
        self.K_diagonal[:-1] += self.link
        self.K_diagonal[1:] += self.link

    def sources(self, times: np.ndarray) -> np.ndarray:
        """(top source, bottom source, ambient) at each time; new last axis of 3."""
        ambient = values_at(self.case.ambient, times) if self.case.side_h > 0 else np.zeros(times.shape)
        return np.stack([self.top.source(times), self.bottom.source(times), ambient], axis=-1)

    def forcing(self, source: np.ndarray) -> np.ndarray:
        """g for one row of `sources`."""
        g = self.side * source[2]
        g[0] += source[0]
        g[-1] += source[1]
        return g

    def net_heating(self, T: np.ndarray, g: np.ndarray) -> np.ndarray:
        """-K T + g: heat gained by each cell, W/m2."""
        q = self.link * (T[:-1] - T[1:])  # downward flux between neighbours
        out = g - self.outer * T
        out[:-1] -= q
        out[1:] += q
        return out

    def inflows(self, T: np.ndarray, source: np.ndarray) -> np.ndarray:
        """Heat entering through the top, the bottom and the sides, W/m2 of stack.

        T and source may hold many times, one per row.
        """
        return np.stack([
            source[..., 0] - self.top_conductance * T[..., 0],
            source[..., 1] - self.bottom_conductance * T[..., -1],
            self.side.sum() * source[..., 2] - T @ self.side,
        ], axis=-1)

    def factorise(self, a: float):
        """Factor C + a K, which is tridiagonal, symmetric and positive definite."""
        d, e, info = dpttrf(self.capacity + a * self.K_diagonal, -a * self.link)
        if info != 0:
            raise FloatingPointError("the time-step matrix is not positive definite")
        return d, e


# ------------------------------------------------------------- time: one step


@dataclass(frozen=True)
class Scheme:
    """A one-step method written as a short list of stages.

    Stage s sits at time t + c[s]*dt and solves
        C (T_s - T_n) = dt * sum_j a[s][j] * heating_j ,   j = 0..s
    The last stage is the new temperature. All implicit stages share the same
    diagonal weight, so one matrix factorisation serves the whole run.
    """

    c: tuple[float, ...]
    a: tuple[tuple[float, ...], ...]

    @property
    def diagonal(self) -> float:
        return self.a[-1][-1]


_g = 2 - np.sqrt(2)  # where the first TR-BDF2 stage ends, as a fraction of dt
_w = np.sqrt(2) / 4

SCHEMES = {
    # Trapezoidal rule to t + g*dt, then BDF2 to t + dt. Second order, L-stable.
    "tr-bdf2": Scheme((0.0, _g, 1.0), ((0.0,), (_g / 2, _g / 2), (_w, _w, _g / 2))),
    # Kept to compare against, not recommended:
    "backward-euler": Scheme((1.0,), ((1.0,),)),
    "crank-nicolson": Scheme((0.0, 1.0), ((0.0,), (0.5, 0.5))),
}


# -------------------------------------------------------------------- results


@dataclass(frozen=True)
class Solution:
    case: Case
    space: Discretisation
    times: np.ndarray  # s, shape (steps + 1,)
    T: np.ndarray  # cell temperatures, shape (steps + 1, cells)
    heat_in: np.ndarray  # cumulative J/m2 through top, bottom, sides; (steps + 1, 3)

    def temperature(self, layer: str, depth: float) -> np.ndarray:
        """History at `depth` metres below the top of a layer.

        Straight-line interpolation between cell centres inside that layer only,
        with the layer's own face temperatures at its ends, so a value is never
        smeared across a contact.
        """
        stack, m = self.case.stack, self.space.mesh
        i = stack.index(layer)
        L = stack.layers[i].thickness
        if not -1e-12 <= depth <= L + 1e-12:
            raise ValueError(f"depth {depth} m is outside layer '{layer}' (0 to {L} m)")
        cells = np.flatnonzero(m.layer == i)
        upper, lower = self._face_temperatures(cells)
        x = np.concatenate([[0.0], m.centres[cells] - stack.faces[i], [L]])
        T = np.column_stack([upper, self.T[:, cells], lower])
        j = int(np.clip(np.searchsorted(x, depth) - 1, 0, x.size - 2))
        f = (depth - x[j]) / (x[j + 1] - x[j])
        return (1 - f) * T[:, j] + f * T[:, j + 1]

    def _face_temperatures(self, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        first, last = cells[0], cells[-1]
        q_in, q_out = self._flux_above(first), self._flux_above(last + 1)
        return (
            self.T[:, first] + q_in * self.space.half[first],
            self.T[:, last] - q_out * self.space.half[last],
        )

    def _flux_above(self, cell: int) -> np.ndarray:
        """Downward flux through the upper edge of a cell (cell = n: bottom face)."""
        s, n = self.space, self.T.shape[1]
        if cell == 0:
            return s.top.source(self.times) - s.top_conductance * self.T[:, 0]
        if cell == n:
            return s.bottom_conductance * self.T[:, -1] - s.bottom.source(self.times)
        return s.link[cell - 1] * (self.T[:, cell - 1] - self.T[:, cell])

    def face_flux(self, i: int) -> np.ndarray:
        """Downward flux, W/m2, at face i (0 = top, then each interface, then bottom)."""
        cells_above = np.concatenate([[0], self.space.interfaces + 1, [self.T.shape[1]]])
        return self._flux_above(int(cells_above[i]))

    @property
    def stored_heat(self) -> np.ndarray:
        """Heat gained since the start, J/m2."""
        return (self.T - self.T[0]) @ self.space.capacity

    @property
    def energy_residual(self) -> np.ndarray:
        """Stored minus supplied heat, J/m2. Should be rounding error only."""
        return self.stored_heat - self.heat_in.sum(axis=1)


# --------------------------------------------------------------- run the case


def simulate(case: Case, t_end: float, dt: float, method: str = "tr-bdf2") -> Solution:
    """March the case from t = 0 to t_end with a fixed step dt."""
    if method not in SCHEMES:
        raise ValueError(f"unknown method '{method}'; choose from {sorted(SCHEMES)}")
    if not (dt > 0 and t_end > 0):
        raise ValueError("dt and t_end must be positive")
    steps = round(t_end / dt)
    if steps < 1 or abs(steps * dt - t_end) > 1e-6 * dt:
        raise ValueError(f"t_end = {t_end:g} s is not a whole number of steps of {dt:g} s")

    space, scheme = Discretisation(case), SCHEMES[method]
    C = space.capacity
    factor = space.factorise(scheme.diagonal * dt)

    times = np.linspace(0.0, t_end, steps + 1)
    stage_times = np.minimum(times[:-1, None] + np.array(scheme.c) * dt, t_end)
    sources = space.sources(stage_times)  # shape (steps, stages, 3)

    T = np.empty((steps + 1, C.size))
    T[0] = case.initial_temperatures(space.mesh)
    stages = np.empty((len(scheme.c), steps, C.size))

    for n in range(steps):
        heating: list[np.ndarray] = []  # -K T + g at each stage
        for s, row in enumerate(scheme.a):
            g = space.forcing(sources[n, s])
            if row[-1] == 0:  # explicit first stage: the known temperature
                stage = T[n]
            else:
                rhs = C * T[n] + dt * row[-1] * g
                for a, r in zip(row, heating):
                    rhs += dt * a * r
                stage, _ = dpttrs(*factor, rhs)
            heating.append(space.net_heating(stage, g))
            stages[s, n] = stage
        T[n + 1] = stage

    # Heat through each boundary, added up with the same weights as the step itself.
    heat_in = np.zeros((steps + 1, 3))
    for s, weight in enumerate(scheme.a[-1]):
        heat_in[1:] += dt * weight * space.inflows(stages[s], sources[:, s])
    heat_in = np.cumsum(heat_in, axis=0)

    solution = Solution(case, space, times, T, heat_in)
    _check(solution)
    return solution


def _check(sol: Solution) -> None:
    """Refuse a broken result and warn about a doubtful one."""
    if not np.isfinite(sol.T).all():
        raise FloatingPointError("solution contains non-finite temperatures")
    excess, span = overshoot(sol)
    if span > 0 and excess > 1e-2 * span:
        log.warning(
            "temperature leaves its physical bounds by %.3g K (%.2g%% of the range); "
            "reduce the time step", excess, 100 * excess / span,
        )


def overshoot(sol: Solution) -> tuple[float, float]:
    """(how far T leaves its physical bounds, size of those bounds), in K.

    Conduction cannot make any point hotter than the hottest, or colder than the
    coldest, of the starting, ambient and outside temperatures. A time step that
    is too long can break this: TR-BDF2 can overshoot by up to about 2.5% next to a
    sudden change, and by less as the step shrinks. simulate() warns above 1%. With a non-zero flux boundary there is no such
    bound and the check returns (0, 0).
    """
    bounds = [sol.T[0].min(), sol.T[0].max()]
    for edge in (sol.space.top, sol.space.bottom):
        b = edge.boundary
        if isinstance(b, HeatFlux):
            if callable(b.flux) or b.flux != 0:
                return 0.0, 0.0
        elif edge.conductance > 0:
            bounds += [f(edge.outside(sol.times)) for f in (np.min, np.max)]
    if sol.case.side_h > 0:
        bounds += [f(values_at(sol.case.ambient, sol.times)) for f in (np.min, np.max)]
    lo, hi = min(bounds), max(bounds)
    return max(0.0, sol.T.max() - hi, lo - sol.T.min()), hi - lo


# ------------------------------------------------- drive with a measured plane


def driven_below(case: Case, layer: str, depth: float, history: Signal) -> Case:
    """Replace everything above a plane by the temperature recorded there.

    The model then starts exactly at the sensor plane, so the source block's
    temperature and the moment of contact are not needed. This is only valid if
    heat is one-dimensional and nothing below the plane depends on what is above
    it other than through the temperature at the plane.
    """
    if callable(case.initial) and not isinstance(case.initial, Mapping):
        raise ValueError("driven_below needs initial temperatures given per layer")
    stack = case.stack.below(layer, depth)
    initial = case.initial
    if isinstance(initial, Mapping):
        initial = {l.name: initial[l.name] for l in stack.layers}
    return replace(case, stack=stack, top=FixedTemperature(history), initial=initial)
