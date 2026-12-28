"""The freeze/compare procedure: does it stay blind, and does it refuse to be rerun?"""
import json
import shutil

import pytest
from conftest import ROOT

from thermoflux.lag_test import compare, end_of_run_gain, freeze, load_campaign
from thermoflux.recording import load_recording

EXAMPLES = ROOT / "examples" / "campaign"
HEAD = """offsets_K = { T1 = 0.0 }
sensor_depth_uncertainty_m = 0.0005
sensor_gain_uncertainty = 0.003
"""


def section(role, stack, files):
    runs = ", ".join(f'{{ file = "{f}", contact_at_s = 0.0 }}' for f in files)
    return f'[{role}]\ncase = "{ROOT}/simulations/planned_{stack}.toml"\nruns = [{runs}]\n'


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    """Freeze while T3 and T5 of the calibration run are unreadable and the held-out file is absent."""
    d = tmp_path_factory.mktemp("campaign")
    shutil.copy(EXAMPLES / "synthetic_bare_1.csv", d / "bare.csv")
    original = (EXAMPLES / "synthetic_steel_6mm_1.csv").read_text()
    label, header, *rows = original.splitlines()
    assert header == "time_s,T1,T2,T3,T5"
    spoiled = [",".join(r.split(",")[:3] + ["HIDDEN", "HIDDEN"]) for r in rows]
    (d / "steel.csv").write_text("\n".join([label, header, *spoiled]) + "\n")
    (d / "c.toml").write_text(HEAD + section("bare", "bare", ["bare.csv"])
                              + section("calibration", "steel_6mm", ["steel.csv"])
                              + section("held_out", "steel_13mm", ["not_recorded_yet.csv"]))
    campaign = load_campaign(d / "c.toml")
    return d, campaign, freeze(campaign, d / "p.json"), original


def test_freeze_never_reads_the_withheld_channels_or_files(frozen):
    d, _, result, _ = frozen
    assert result["lag_difference"]["T3"]["value_s"] == pytest.approx(3.3, abs=0.2)
    assert result["predicted_change"]["held_out"]["T1 with T5"] == pytest.approx(3.5e-5, rel=0.05)
    assert set(result["files_used"]) == {"bare.csv", "steel.csv"}
    assert result["synthetic"] and json.loads((d / "p.json").read_text()) == result


def test_a_frozen_prediction_cannot_be_overwritten(frozen):
    d, campaign, _, _ = frozen
    with pytest.raises(FileExistsError, match="will not be overwritten"):
        freeze(campaign, d / "p.json")


def test_compare_needs_a_frozen_prediction_and_unchanged_files(frozen):
    d, campaign, _, original = frozen
    with pytest.raises(FileNotFoundError, match="freeze step first"):
        compare(campaign, d / "missing.json")
    spoiled = (d / "steel.csv").read_text()
    (d / "steel.csv").write_text(original)  # not the file the prediction was made from
    with pytest.raises(RuntimeError, match="have changed"):
        compare(campaign, d / "p.json")
    (d / "steel.csv").write_text(spoiled)


def test_whole_procedure_on_one_calibration_run(tmp_path):
    for f in ("synthetic_bare_1.csv", "synthetic_steel_6mm_1.csv"):
        shutil.copy(EXAMPLES / f, tmp_path / f)
    (tmp_path / "c.toml").write_text(HEAD + section("bare", "bare", ["synthetic_bare_1.csv"])
                                     + section("calibration", "steel_6mm", ["synthetic_steel_6mm_1.csv"])
                                     + section("held_out", "steel_13mm", []))
    campaign = load_campaign(tmp_path / "c.toml")
    freeze(campaign, tmp_path / "p.json")
    r = compare(campaign, tmp_path / "p.json")
    assert "held_out" not in r and r["synthetic"]
    assert abs(r["calibration"]["measured_over_predicted"] - 1) < 0.2
    assert r["calibration"]["gain_check_passed"]


def test_a_hidden_heat_loss_is_recorded_not_refused(tmp_path):
    shutil.copy(EXAMPLES / "synthetic_bare_1.csv", tmp_path / "bare.csv")
    label, header, *rows = (EXAMPLES / "synthetic_steel_6mm_1.csv").read_text().splitlines()
    table = [[float(x) for x in r.split(",")] for r in rows]
    for row in table:  # T2 reads 1% high, more than the whole heat loss
        row[2] = 21 + 1.01 * (row[2] - 21)
    (tmp_path / "steel.csv").write_text("\n".join([label, header, *(",".join(map(str, r)) for r in table)]) + "\n")
    (tmp_path / "c.toml").write_text(HEAD + section("bare", "bare", ["bare.csv"])
                                     + section("calibration", "steel_6mm", ["steel.csv"])
                                     + section("held_out", "steel_13mm", []))
    result = freeze(load_campaign(tmp_path / "c.toml"), tmp_path / "p.json")
    assert result["heat_loss_fitted_as_zero"] == [True]


def test_too_many_pilots_or_a_repeated_file_are_refused(tmp_path):
    def load(bare, steel):
        (tmp_path / "c.toml").write_text(HEAD + section("bare", "bare", bare)
                                         + section("calibration", "steel_6mm", steel)
                                         + section("held_out", "steel_13mm", []))
        return load_campaign(tmp_path / "c.toml")
    with pytest.raises(ValueError, match="first 2 bare"):
        load(["a.csv", "b.csv", "c.csv"], ["d.csv"])
    with pytest.raises(ValueError, match="listed twice"):
        load(["a.csv"], ["a.csv"])


def test_end_of_run_gain_finds_a_probe_that_reads_low():
    data = load_recording(EXAMPLES / "synthetic_steel_6mm_1.csv")
    gain, rise = end_of_run_gain(data, "T1", "T3", 21.0)
    assert abs(gain) < 0.003 and 4 < rise < 7
    data.channels["T3"][:] = 21 + 0.98 * (data.channels["T3"] - 21)
    assert end_of_run_gain(data, "T1", "T3", 21.0)[0] == pytest.approx(gain - 0.02, abs=1e-3)
    with pytest.raises(ValueError, match="too little"):
        end_of_run_gain(data, "T1", "T3", 26.5)
