"""Exact solutions used to check the solver. Nothing here uses the solver's code.

1. Textbook series for a single slab.
2. The steady state of a layered wall, from resistances in series.
3. A layered stack with contact resistance, side loss, different starting
   temperatures and a lagging sensor: solved exactly in the Laplace domain and
   transformed back numerically. This one covers the planned experiment itself.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

# ------------------------------------------------------------- 1. single slab


def slab_fixed_faces(x, t, L, alpha, T0, Ts, terms=400):
    """Slab at T0; both faces held at Ts from t = 0."""
    n = 2 * np.arange(terms) + 1
    s = np.sin(np.multiply.outer(x, n * np.pi / L)) * np.exp(-alpha * (n * np.pi / L) ** 2 * t) / n
    return Ts + (T0 - Ts) * 4 / np.pi * s.sum(axis=-1)


def slab_convection(x, t, L, k, alpha, h, T0, Tinf, terms=60):
    """Slab at T0; insulated at x = 0, convection at x = L from t = 0."""
    Bi = h * L / k
    z = np.array([
        brentq(lambda z: z * np.sin(z) - Bi * np.cos(z), n * np.pi, (n + 0.5) * np.pi)
        for n in range(terms)
    ])
    c = 4 * np.sin(z) / (2 * z + np.sin(2 * z))
    s = c * np.exp(-(z**2) * alpha * t / L**2) * np.cos(np.multiply.outer(x, z / L))
    return Tinf + (T0 - Tinf) * s.sum(axis=-1)


def slab_flux(x, t, L, k, alpha, q, T0, terms=400):
    """Slab at T0; constant flux q into x = 0, insulated at x = L."""
    x = np.asarray(x, float)
    n = np.arange(1, terms + 1)
    y = 1 - x / L
    Fo = alpha * t / L**2
    s = ((-1.0) ** n / n**2 * np.exp(-((n * np.pi) ** 2) * Fo)
         * np.cos(np.multiply.outer(y, n * np.pi))).sum(axis=-1)
    return T0 + q * L / k * (Fo + y**2 / 2 - 1 / 6 - 2 / np.pi**2 * s)


# ------------------------------------------------------------- 2. steady wall


def steady_wall(layers, R, h_top, T_top, h_bottom, T_bottom):
    """Flux and (top, bottom) face temperatures of each layer; layers = [(k, L), ...]."""
    total = 1 / h_top + sum(L / k for k, L in layers) + sum(R) + 1 / h_bottom
    q = (T_top - T_bottom) / total
    T, faces = T_top - q / h_top, []
    for i, (k, L) in enumerate(layers):
        faces.append((T, T - q * L / k))
        T = faces[-1][1] - (q * R[i] if i < len(R) else 0)
    return q, faces


# ----------------------------------------------- 3. layered stack, transient


@dataclass(frozen=True)
class ExactStack:
    """Temperatures are measured from ambient, which must be constant.

    layers: (k, rho*cp, thickness, starting temperature) from top to bottom
    R: contact resistances
    loss: side loss per unit volume, h_side * P / A, W/(m3 K)
    top: ("convection", h) or ("temperature", F) where F(s) is the Laplace
         transform of the face temperature and accepts arrays
    h_bottom: convection coefficient at the bottom face

    Transforming the heat equation in time turns it, in each layer, into
        k F'' - (loss + rho cp s) F = -rho cp T0
    whose solution is a constant plus two exponentials. The unknown coefficients
    follow from the conditions at the faces and contacts, a small linear system.
    """

    layers: list[tuple[float, float, float, float]]
    R: list[float]
    loss: float
    top: tuple[str, float | Callable[[complex], complex]]
    h_bottom: float

    def transform(self, s, layer: int, depth: float) -> np.ndarray:
        """Laplace transform of the temperature at a point, for an array of s."""
        s = np.asarray(s, complex)
        N = len(self.layers)
        k, c, L, T0 = np.array(self.layers, float).T
        S = s[..., None]  # last axis: layer
        m = np.sqrt((self.loss + c * S) / k)
        base = c * T0 / (self.loss + c * S)
        e = np.exp(-m * L)
        # In layer i: F = base + a exp(-m x) + b exp(-m (L - x)); unknowns a, b.
        # Flux downward: k m [a exp(-m x) - b exp(-m (L - x))].
        A = np.zeros(s.shape + (2 * N, 2 * N), complex)
        y = np.zeros(s.shape + (2 * N,), complex)
        km = k * m
        kind, value = self.top
        if kind == "convection":  # flux in = -h F(0)
            A[..., 0, 0] = km[..., 0] + value
            A[..., 0, 1] = (value - km[..., 0]) * e[..., 0]
            y[..., 0] = -value * base[..., 0]
        elif kind == "temperature":
            A[..., 0, 0], A[..., 0, 1] = 1, e[..., 0]
            y[..., 0] = value(s) - base[..., 0]
        else:
            raise ValueError(kind)
        for i in range(N - 1):
            a, b, flux, jump = 2 * i, 2 * i + 1, 2 * i + 1, 2 * i + 2
            out_a, out_b = km[..., i] * e[..., i], -km[..., i]  # flux leaving layer i
            A[..., flux, a], A[..., flux, b] = out_a, out_b
            A[..., flux, a + 2] = -km[..., i + 1]
            A[..., flux, b + 2] = km[..., i + 1] * e[..., i + 1]
            A[..., jump, a] = e[..., i] - self.R[i] * out_a
            A[..., jump, b] = 1 - self.R[i] * out_b
            A[..., jump, a + 2], A[..., jump, b + 2] = -1, -e[..., i + 1]
            y[..., jump] = base[..., i + 1] - base[..., i]
        h = self.h_bottom  # flux out = h F(L)
        A[..., -1, -2] = (km[..., -1] - h) * e[..., -1]
        A[..., -1, -1] = -km[..., -1] - h
        y[..., -1] = h * base[..., -1]
        ab = np.linalg.solve(A, y[..., None])[..., 0]
        i = layer
        return (base[..., i] + ab[..., 2 * i] * np.exp(-m[..., i] * depth)
                + ab[..., 2 * i + 1] * np.exp(-m[..., i] * (L[i] - depth)))

    def temperature(self, t, layer: int, depth: float, tau: float = 0.0) -> np.ndarray:
        """History at a point, as read by a sensor with first-order lag tau."""
        T0 = self.layers[layer][3]
        return invert_laplace(
            lambda s: (self.transform(s, layer, depth) + tau * T0) / (1 + tau * s), t
        )


def invert_laplace(F, t, terms: int = 20) -> np.ndarray:
    """Fixed Talbot method (Abate and Valko 2004, doi 10.1002/nme.995).

    20 terms give roughly ten correct digits, about the limit in double precision.
    """
    t = np.atleast_1d(np.asarray(t, float))[:, None]
    r = 2 * terms / (5 * t)
    theta = np.arange(1, terms) * np.pi / terms
    cot = 1 / np.tan(theta)
    s = r * theta * (cot + 1j)  # nodes, one row per time
    slope = theta + (theta * cot - 1) * cot
    first = 0.5 * np.exp(r * t) * F(r + 0j).real
    rest = (np.exp(t * s) * F(s) * (1 + 1j * slope)).real
    return r[:, 0] / terms * (first[:, 0] + rest.sum(axis=1))
