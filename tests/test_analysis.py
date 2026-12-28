"""Estimation, identifiability, uncertainty and the lag test, on SYNTHETIC data only.

The data come from the exact solution, so these tests do not fit the solver to itself.
"""
from dataclasses import replace

import numpy as np
import pytest
from conftest import ROOT

from thermoflux import load_run
from thermoflux.driven_model import DrivenModel, Inputs
from thermoflux.estimation import fit, fit_lag_difference, fit_run, jacobian
from thermoflux.identifiability import analyse
from thermoflux.lag_prediction import decide, delays, predict_change, ratio_change
from thermoflux.recording import Recording, load_recording
from thermoflux.reference import ExactStack, invert_laplace
from thermoflux.synthetic import (Probe, diffusive_core, exact_recording, first_order, two_paths,
                                  with_noise)
from thermoflux.uncertainty import budget, shift_per_unit

R, H, MID = 3e-4, 2.5, 0.00635
TRUE, AWAY = Inputs(R, H), Inputs(2e-4, 5.0)


@pytest.fixture(scope="module")
def steel():
    return load_run(ROOT / "simulations" / "planned_steel_6mm.toml")


@pytest.fixture(scope="module")
def data(steel):
    probe = lambda layer, tau: Probe(layer, MID, first_order(tau))
    return exact_recording(steel, {"T1": probe("block_1", 1.0), "T2": probe("block_2", 1.0),
                                   "T3": probe("block_1", 4.3), "T5": probe("block_2", 4.3)}, 600)


def error(f):
    return f["R"] / R - 1


def test_fit_recovers_known_values(steel, data):
    f = fit_run(DrivenModel(steel, "T1", "T2"), data, AWAY)
    assert abs(error(f)) < 5e-4
    assert f["h_loss"] == pytest.approx(H, rel=5e-3)
    assert f.rmse < 1e-3 and not f.at_limit


def test_ignored_lag_biases_R_in_opposite_directions_and_matched_sensors_do_not(steel, data):
    assert 0.10 < error(fit_run(DrivenModel(steel, "T1", "T5"), data, AWAY)) < 0.20
    assert -0.20 < error(fit_run(DrivenModel(steel, "T3", "T2"), data, AWAY)) < -0.10
    assert abs(error(fit_run(DrivenModel(steel, "T3", "T5"), data, AWAY))) < 1e-3


@pytest.mark.parametrize("driver, output, sign", [("T1", "T5", 1), ("T3", "T2", -1)])
def test_supplying_the_lag_removes_the_bias_whichever_sensor_is_slow(steel, data, driver, output, sign):
    known = replace(AWAY, lag_difference=sign * 3.3)
    assert abs(error(fit_run(DrivenModel(steel, driver, output), data, known))) < 0.01


def test_noise_does_not_pull_a_jointly_fitted_lag_to_a_false_value(steel, data):
    """An earlier version filtered the recording, which rewarded a false negative lag."""
    noisy = with_noise(data, 0.05, np.random.default_rng(1))
    f = fit_run(DrivenModel(steel, "T1", "T5"), noisy, AWAY, ("R", "h_loss", "lag_difference"))
    assert f["lag_difference"] == pytest.approx(3.2, abs=0.4)
    assert abs(error(f)) < 0.03


def test_quoted_standard_error_matches_repeated_noise(steel, data):
    model = DrivenModel(steel, "T1", "T2", dt=1.0)
    fits = [fit_run(model, with_noise(data, 0.05, np.random.default_rng(s)), TRUE) for s in range(12)]
    scatter = np.std([error(f) for f in fits], ddof=1)
    # 12 samples: the ratio of standard deviations should fall in this range 99.8% of the time.
    assert 0.35 < scatter / np.mean([f.standard_error["R"] for f in fits]) < 1.75


def test_lag_difference_from_two_sensors_side_by_side():
    t = np.arange(0, 60, 0.25)
    fast = 1 - np.exp(-t / 5)
    slow = 1 - (5 * np.exp(-t / 5) - 3 * np.exp(-t / 3)) / 2
    d, _, rmse = fit_lag_difference(t, fast, slow)
    assert d == pytest.approx(3.0, abs=0.01) and rmse < 1e-3


def test_indistinguishable_inputs_are_refused(steel, data):
    def residual(x):
        return np.linspace(0, 1, 50) * (np.log(x.R) + np.log(x.h_loss)) - 1
    with pytest.raises(RuntimeError, match="cannot be told apart"):
        fit(residual, TRUE, ("R", "h_loss"))


def test_identifiability_separates_easy_from_hopeless():
    t = np.linspace(0, 1, 100)
    easy = analyse(np.column_stack([np.ones(100), t - t.mean()]), ("R", "h_loss"), 0.1)
    assert easy.condition == pytest.approx(1) and abs(easy.correlation[0, 1]) < 1e-12
    assert easy.standard_error["R"] == pytest.approx(0.1 / 10)
    close = analyse(np.column_stack([t, t + 1e-3 * t**2]), ("R", "h_loss"), 0.1)
    assert close.condition > 1000 and close.standard_error["R"] > 100 * close.alone["R"]


def test_steel_conductivity_and_contact_resistance_are_confounded_in_one_run(steel, data):
    residual = lambda x: DrivenModel(steel, "T1", "T2").residual(data, x)
    names = ("R", "h_loss", "scale_k_layer")
    a = analyse(jacobian(residual, TRUE, names), names, 0.05)
    assert a.correlation[0, 2] > 0.99
    assert a.standard_error["R"] > 20 * a.alone["R"]


def test_linear_budget_agrees_with_refitting(steel, data):
    """Fit with a 3% wrong heat capacity and compare with the predicted shift."""
    residual = lambda x: DrivenModel(steel, "T1", "T2").residual(data, x)
    per_unit = shift_per_unit(residual, TRUE, ("R", "h_loss"), ("scale_c_block",))[0, 0]
    refit = fit_run(DrivenModel(steel, "T1", "T2"), data, replace(TRUE, scale_c_block=1.03))
    assert error(refit) == pytest.approx(per_unit * 0.03, rel=0.1)
    b = budget(residual, TRUE, ("R", "h_loss"), {"scale_c_block": 0.03, "offset": 0.03}, 0.05)
    assert b["scale_c_block"] == pytest.approx(abs(per_unit) * 0.03, rel=1e-6)
    assert b["total"] == pytest.approx(np.sqrt(b["scale_c_block"]**2 + b["offset"]**2 + b["noise"]**2))


@pytest.mark.parametrize("name", ["bare", "steel_6mm", "steel_13mm"])
def test_delay_formula_equals_the_exact_mean_delay(name):
    """An independent check of the screening ratio's denominator.

    The mean delay of a linear system is -H'(0) for a transfer function with H(0) = 1.
    """
    run = load_run(ROOT / "simulations" / f"planned_{name}.toml")
    low = run.case.stack.below("block_1", MID)
    exact = ExactStack([(l.material.conductivity, l.material.heat_capacity, l.thickness, 0.0) for l in low.layers],
                       list(low.contact_resistance), 0.0, ("temperature", lambda s: 1 + 0 * s), 0.0)
    H = lambda s: exact.transform(np.array([s]), len(low.layers) - 1, MID)[0].real
    s = 1e-5
    slope = (4 * H(s) - H(2 * s) - 3) / (2 * s)  # one-sided, second order
    assert delays(run, "T1", "T2", R)[2] == pytest.approx(-slope, rel=1e-4)


def test_predicted_change_does_not_depend_on_R_but_the_relative_change_does(steel):
    low, high = (predict_change(steel, "T1", "T5", r, 3.3) for r in (2.5e-4, 3.5e-4))
    assert high == pytest.approx(low, rel=0.01)
    assert low == pytest.approx(ratio_change(steel, "T1", "T5", 3.3), rel=0.2)


def test_decision_rule():
    assert decide(1.0, 0.1) == "supported"
    assert decide(1.1, 0.1) == "inconclusive"
    assert decide(1.6, 0.1) == "rejected" and decide(0.4, 0.1) == "rejected"


@pytest.mark.parametrize("response", [first_order(4.3), diffusive_core(4.3), two_paths(4.3, 1.0, 0.5)])
def test_synthetic_sensors_have_the_stated_mean_lag_and_settle_fully(response):
    s = 1e-6
    assert (1 - response(s)) / s == pytest.approx(4.3, rel=1e-3)
    assert invert_laplace(lambda p: response(p) / p, 200.0)[0] == pytest.approx(1, abs=1e-6)


def test_recording_keeps_its_synthetic_label_and_refuses_gaps(tmp_path, data):
    f = tmp_path / "run.csv"
    data.save(f)
    back = load_recording(f)
    assert back.synthetic and f.read_text().startswith("# SYNTHETIC")
    assert np.allclose(back.channels["T5"], data.channels["T5"], atol=1e-4)
    f.write_text("time_s,T1\n0,21\n1,\n2,22\n")
    with pytest.raises(ValueError, match="T1 has 1 missing"):
        load_recording(f)


def test_offsets_are_subtracted_only_where_given():
    r = Recording(np.array([0.0, 1.0]), {"T1": np.array([21.0, 22.0]), "T2": np.array([21.0, 21.0])}, True)
    c = r.corrected({"T1": 0.1})
    assert np.allclose(c.channels["T1"], [20.9, 21.9]) and np.allclose(c.channels["T2"], 21)
    with pytest.raises(ValueError, match="no channel"):
        r.corrected({"T9": 0.1})


def test_fit_recording_script_on_the_example_file():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "scripts/fit_recording.py", "simulations/planned_steel_6mm.toml",
                        "examples/synthetic_steel_6mm.csv"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "SYNTHETIC data" in r.stdout and "WARNING" not in r.stdout
    fitted = float(r.stdout.split("R      = ")[1].split()[0])
    assert fitted == pytest.approx(3e-4, rel=0.02)
