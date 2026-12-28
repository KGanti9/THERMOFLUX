"""The solver against exact solutions, and its rate of convergence."""
from dataclasses import replace

import numpy as np
import pytest
from conftest import exact_of
from scipy.special import erfc

from thermoflux import (Case, Convection, FixedTemperature, HeatFlux, Layer, Material, Stack,
                        driven_below, first_order_lag, simulate)
from thermoflux import reference as ref

AL = Material("Al", 2700, 896, 167)
STEEL = Material("304", 7900, 500, 15)
L = 0.0127


def slab(cells, material=AL):
    return Stack([Layer("slab", material, L, cells)], [])


def order(errors, factor=2):
    return np.log(np.array(errors[:-1]) / np.array(errors[1:])) / np.log(factor)


# ---- the references themselves


def test_laplace_inversion_reproduces_erfc():
    t = np.array([0.01, 0.1, 1, 10, 1000])
    got = ref.invert_laplace(lambda s: np.exp(-np.sqrt(s)) / s, t)
    assert np.allclose(got, erfc(0.5 / np.sqrt(t)), atol=1e-10)


def test_layered_reference_agrees_with_textbook_series():
    t = [0.1, 1, 3]
    exact = ref.ExactStack([(AL.conductivity, AL.heat_capacity, L, 1.0)], [], 0,
                           ("convection", 0.0), 5000.0)
    series = [ref.slab_convection(0.004, ti, L, AL.conductivity, AL.diffusivity, 5000, 1, 0)
              for ti in t]
    assert np.allclose(exact.temperature(t, 0, 0.004), series, atol=1e-10)


# ---- single slab, one test per kind of boundary


def test_fixed_faces_converges_at_second_order_in_space():
    errors = []
    for n in (10, 20, 40):
        s = simulate(Case(slab(n), FixedTemperature(0), FixedTemperature(0), 1.0), 0.5, 0.5 / 2000)
        exact = ref.slab_fixed_faces(s.space.mesh.centres, 0.5, L, AL.diffusivity, 1.0, 0.0)
        errors.append(np.abs(s.T[-1] - exact).max())
    assert np.all(np.abs(order(errors) - 2) < 0.1)
    assert errors[-1] < 1e-3


def test_time_stepping_converges_at_second_order():
    # The first cosine mode of the mesh decays as one exponential, so this isolates time error.
    n = 40
    mode = lambda x: np.cos(np.pi * x / L)
    dx = L / n
    rate = AL.diffusivity * 4 / dx**2 * np.sin(np.pi / (2 * n)) ** 2
    case = Case(slab(n), HeatFlux(0), HeatFlux(0), mode)
    errors = []
    for steps in (10, 20, 40):
        s = simulate(case, 0.5, 0.5 / steps)
        errors.append(np.abs(s.T[-1] - np.exp(-rate * 0.5) * s.T[0]).max())
    assert np.all(np.abs(order(errors) - 2) < 0.1)


def test_convection_slab():
    h, t = 2000.0, 5.0
    s = simulate(Case(slab(40), HeatFlux(0), Convection(h, 20.0), 43.0), t, 0.01)
    exact = ref.slab_convection(s.space.mesh.centres, t, L, AL.conductivity, AL.diffusivity,
                                h, 43.0, 20.0)
    assert np.abs(s.T[-1] - exact).max() < 1e-3


def test_flux_slab():
    q, t = 5000.0, 2.0
    s = simulate(Case(slab(40), HeatFlux(q), HeatFlux(0), 20.0), t, 0.01)
    exact = ref.slab_flux(s.space.mesh.centres, t, L, AL.conductivity, AL.diffusivity, q, 20.0)
    assert np.abs(s.T[-1] - exact).max() < 1e-4


# ---- layers and contacts


def test_steady_wall_with_contact_resistance_is_exact():
    R = [3e-4, 5e-4]
    st = Stack([Layer("a", AL, L, 3), Layer("b", STEEL, 0.006, 5), Layer("c", AL, L, 4)], R)
    s = simulate(Case(st, Convection(500, 43), Convection(800, 20), 30.0), 20000, 100)
    q, faces = ref.steady_wall([(167, L), (15, 0.006), (167, L)], R, 500, 43, 800, 20)
    for name, thick, (top, bottom) in zip("abc", (L, 0.006, L), faces):
        assert s.temperature(name, 0)[-1] == pytest.approx(top, abs=1e-8)
        assert s.temperature(name, thick)[-1] == pytest.approx(bottom, abs=1e-8)
    for i in range(4):
        assert s.face_flux(i)[-1] == pytest.approx(q, rel=1e-8)


def test_planned_experiment_matches_exact_solution(planned):
    """Warm block, contact resistance, side and end loss, sensor lag: all at once."""
    case, exact = planned.case, exact_of(planned.case)
    t = np.array([0.5, 1, 2, 5, 10, 30, 120, 600, 1200])
    errors = []
    for f in (1, 2):
        s = simulate(replace(case, stack=case.stack.refined(f)), 1200, 0.1 / f)
        i = np.rint(t * 10 * f).astype(int)
        errors.append(max(
            np.abs(q.read(s)[i] - case.ambient - exact.temperature(
                t, case.stack.index(q.layer), q.depth, q.time_constant)).max()
            for q in planned.sensors))
    assert errors[0] < 2e-3
    assert order(errors)[0] == pytest.approx(2, abs=0.15)


def test_driven_model_matches_exact_solution(planned):
    """T1 follows 10(1 - exp(-t/8)); everything above the T1 plane is removed."""
    a = 1 / 8
    case = driven_below(planned.case, "block_1", 0.00635, lambda t: 21 + 10 * (1 - np.exp(-a * t)))
    s = simulate(case, 300, 0.1)
    st = case.stack
    thickness = [0.00635, 0.00635, 0.0127]  # half of block_1, steel, block_2
    exact = ref.ExactStack(
        [(l.material.conductivity, l.material.heat_capacity, d, 0.0)
         for l, d in zip(st.layers, thickness)],
        list(st.contact_resistance), case.side_h * st.perimeter / st.area,
        ("temperature", lambda p: 10 * (1 / p - 1 / (p + a))), 2.5)
    t = np.array([5, 20, 60, 300])
    got = s.temperature("block_2", 0.00635)[np.rint(t * 10).astype(int)] - 21
    assert np.abs(got - exact.temperature(t, 2, 0.00635)).max() < 5e-4


# ---- sensor


def test_sensor_step_and_ramp_responses():
    t = np.linspace(0, 20, 201)
    assert np.allclose(first_order_lag(t, np.ones_like(t), 3.0, start=0.0), 1 - np.exp(-t / 3))
    ramp = 2 * t - 2 * 3.0 * (1 - np.exp(-t / 3))
    assert np.allclose(first_order_lag(t, 2 * t, 3.0), ramp)


def test_sensor_is_stable_when_far_faster_than_the_step():
    t = np.arange(0, 10.0, 1.0)
    local = np.sin(t)
    assert np.allclose(first_order_lag(t, local, 1e-6), local, atol=1e-5)
