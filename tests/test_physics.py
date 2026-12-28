"""Conservation, symmetry, limits, and the claims the experiment rests on."""
import logging
from dataclasses import replace

import numpy as np
import pytest

from thermoflux import (Case, Convection, FixedTemperature, HeatFlux, History, Layer, Material,
                        Stack, driven_below, first_order_lag, overshoot, simulate)

AL = Material("Al", 2700, 896, 167)
STEEL = Material("304", 7900, 500, 15)


def two_blocks(R, cells=20, **kw):
    return Stack([Layer("a", AL, 0.0127, cells), Layer("b", AL, 0.0127, cells)], [R], **kw)


@pytest.mark.parametrize("method", ["tr-bdf2", "backward-euler", "crank-nicolson"])
def test_energy_balance_closes_with_every_heat_path_active(method):
    st = Stack([Layer("a", AL, 0.01, 7), Layer("b", STEEL, 0.006, 9)], [2e-4], 0.0026, 0.2)
    case = Case(st, HeatFlux(lambda t: 800 * np.sin(t / 9)), Convection(40, lambda t: 20 + t / 50),
                {"a": 43, "b": 21}, side_h=8, ambient=lambda t: 22 - t / 100)
    s = simulate(case, 100, 0.5, method)
    assert np.abs(s.heat_in[-1]).min() > 100  # each path really carries heat
    assert np.abs(s.energy_residual).max() < 1e-9 * np.abs(s.heat_in).max()


def test_reported_face_fluxes_account_for_the_heat_stored_in_each_layer():
    """Independent of the solver's own tally: integrate reported fluxes over time."""
    s = simulate(Case(two_blocks(3e-4), HeatFlux(0), Convection(300, 20), {"a": 43, "b": 21}),
                 60, 0.05)
    q = s.face_flux(1) - s.face_flux(2)
    supplied = np.sum((q[1:] + q[:-1]) / 2 * np.diff(s.times))
    in_b = s.space.mesh.layer == 1
    stored = (s.T[-1, in_b] - s.T[0, in_b]) @ s.space.capacity[in_b]
    assert supplied == pytest.approx(stored, rel=1e-3)


def test_insulated_blocks_settle_at_the_mixing_temperature():
    st = Stack([Layer("a", AL, 0.0127, 10), Layer("b", STEEL, 0.005, 10)], [3e-4])
    s = simulate(Case(st, HeatFlux(0), HeatFlux(0), {"a": 43, "b": 21}), 2000, 1)
    ca, cb = AL.heat_capacity * 0.0127, STEEL.heat_capacity * 0.005
    assert np.allclose(s.T[-1], (43 * ca + 21 * cb) / (ca + cb), atol=1e-8)


def test_thin_blocks_follow_the_two_lump_exponential():
    """With R far above the internal resistance the gap closes at 2/(R C)."""
    R = 0.05
    s = simulate(Case(two_blocks(R, 5), HeatFlux(0), HeatFlux(0), {"a": 43, "b": 21}), 600, 1)
    gap = s.T[:, :5].mean(axis=1) - s.T[:, 5:].mean(axis=1)
    C = AL.heat_capacity * 0.0127
    assert np.allclose(gap, 22 * np.exp(-2 * s.times / (R * C)), atol=0.02)


def test_huge_contact_resistance_isolates_the_layers():
    s = simulate(Case(two_blocks(1e9), HeatFlux(0), HeatFlux(0), {"a": 43, "b": 21}), 600, 1)
    assert np.allclose(s.T[-1], s.T[0], atol=1e-5)


def test_zero_contact_resistance_equals_one_thicker_block():
    one = Stack([Layer("ab", AL, 0.0254, 40)], [])
    hot = lambda x: np.where(x < 0.0127, 43.0, 21.0)
    a = simulate(Case(two_blocks(0.0), HeatFlux(0), HeatFlux(0), hot), 5, 0.05)
    b = simulate(Case(one, HeatFlux(0), HeatFlux(0), hot), 5, 0.05)
    assert np.allclose(a.T, b.T, atol=1e-10)


def test_temperature_jumps_across_a_contact_by_flux_times_resistance():
    R = 3e-4
    s = simulate(Case(two_blocks(R), HeatFlux(0), HeatFlux(0), {"a": 43, "b": 21}), 10, 0.1)
    jump = s.temperature("a", 0.0127) - s.temperature("b", 0.0)
    assert np.allclose(jump[1:], (R * s.face_flux(1))[1:], rtol=1e-9)
    assert jump[1] > 5


def test_turning_the_stack_over_mirrors_the_answer():
    st = Stack([Layer("a", AL, 0.01, 8), Layer("b", STEEL, 0.006, 6)], [2e-4])
    flipped = Stack(st.layers[::-1], [2e-4])
    a = simulate(Case(st, Convection(50, 20), HeatFlux(300), {"a": 43, "b": 21}), 60, 0.5)
    b = simulate(Case(flipped, HeatFlux(300), Convection(50, 20), {"a": 43, "b": 21}), 60, 0.5)
    assert np.allclose(a.T, b.T[:, ::-1], atol=1e-9)


def test_side_loss_alone_is_a_simple_exponential():
    st = Stack([Layer("a", AL, 0.0127, 6)], [], area=0.0508**2, perimeter=4 * 0.0508)
    s = simulate(Case(st, HeatFlux(0), HeatFlux(0), 43.0, side_h=10, ambient=21.0), 1200, 1)
    rate = 10 * (4 / 0.0508) / AL.heat_capacity
    assert np.allclose(s.T[-1], 21 + 22 * np.exp(-rate * 1200), atol=1e-4)


def test_contact_shock_rings_with_crank_nicolson_but_not_with_tr_bdf2():
    case = Case(two_blocks(1e-6, 60), HeatFlux(0), HeatFlux(0), {"a": 43, "b": 21})
    good, bad = simulate(case, 20, 0.5), simulate(case, 20, 0.5, "crank-nicolson")
    # Sign changes in the step-to-step change of the cell next to the contact.
    flips = lambda s: np.sum(np.diff(np.sign(np.diff(s.T[:, 59]))) != 0)
    assert flips(bad) > 10 and flips(good) <= 2


def test_unphysical_temperatures_raise_a_warning(caplog):
    case = Case(Stack([Layer("a", AL, 0.0127, 40)], []), FixedTemperature(0), HeatFlux(0), 1.0)
    with caplog.at_level(logging.WARNING):
        assert overshoot(simulate(case, 5, 0.0005))[0] < 1e-3
        assert not caplog.records
        assert overshoot(simulate(case, 5, 0.5, "crank-nicolson"))[0] > 0.1
        assert "physical bounds" in caplog.text


# ---- what the three-block design relies on


def _driven_T2(planned, tau1, tau2):
    """T2 predicted from a lagged T1, and what a lagged T2 sensor would show."""
    full = simulate(planned.case, 300, 0.05)
    T1 = first_order_lag(full.times, full.temperature("block_1", 0.00635), tau1)
    T2 = first_order_lag(full.times, full.temperature("block_2", 0.00635), tau2)
    driven = driven_below(planned.case, "block_1", 0.00635, History(full.times, T1))
    return simulate(driven, 300, 0.05).temperature("block_2", 0.00635), T2


def test_driving_from_T1_reproduces_the_full_model(planned):
    predicted, T2 = _driven_T2(planned, 0, 0)
    assert np.abs(predicted - T2).max() < 1e-3


def test_equal_lags_cancel_and_unequal_lags_do_not(planned):
    predicted, T2 = _driven_T2(planned, 4.3, 4.3)
    assert np.abs(predicted - T2).max() < 1e-3
    predicted, T2 = _driven_T2(planned, 1.0, 4.3)
    assert np.abs(predicted - T2).max() > 0.1


def test_equal_lags_do_not_cancel_if_the_stack_starts_warm(planned):
    """The uniform start is what makes the cancellation work."""
    warm = replace(planned.case, initial={**planned.case.initial, "block_2": 24.0})
    predicted, T2 = _driven_T2(replace(planned, case=warm), 4.3, 4.3)
    assert np.abs(predicted - T2).max() > 0.1
