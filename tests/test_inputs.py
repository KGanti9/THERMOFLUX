"""Bad inputs must be refused, and files must mean what they say."""
import subprocess
import sys

import numpy as np
import pytest
from conftest import ROOT

from thermoflux.recording import load_recording
from thermoflux import (Case, FixedTemperature, HeatFlux, History, Layer, Material, Stack,
                        estimate_numerical_error, load_history, load_materials, load_run, simulate)

AL = Material("Al", 2700, 896, 167)
PLANNED = ROOT / "simulations" / "planned_steel_6mm.toml"


def edited(tmp_path, old, new):
    text = PLANNED.read_text().replace(
        "../materials/materials.toml", str(ROOT / "materials" / "materials.toml"))
    assert old in text
    f = tmp_path / "case.toml"
    f.write_text(text.replace(old, new))
    return f


def test_every_material_has_a_source_and_plausible_units():
    for m in load_materials(ROOT / "materials" / "materials.toml").values():
        assert m.source.startswith("https://") and m.basis == "published"
        assert 500 < m.density < 10000 and 300 < m.specific_heat < 2000


def test_material_without_source_is_refused(tmp_path):
    f = tmp_path / "m.toml"
    f.write_text('[x]\nname="x"\nbasis="published"\n')
    with pytest.raises(ValueError, match="no source"):
        load_materials(f)


def test_config_becomes_the_intended_stack(planned):
    st = planned.case.stack
    assert [l.name for l in st.layers] == ["source", "block_1", "steel", "block_2"]
    assert st.perimeter / st.area == pytest.approx(4 / 0.0508)
    assert planned.case.initial["source"] == 43.0
    assert st.layers[2].material.conductivity == 15.0


@pytest.mark.parametrize("old, new, message", [
    ("side_h_W_m2K = 2.5", "side_h_Wm2K = 2.5", "unknown"),
    ('between = ["source", "block_1"]', 'between = ["source", "steel"]', "exactly"),
    ('material = "stainless_304"', 'material = "steel"', "unknown material"),
    ('layer = "block_2"\ndepth_m = 0.00635', 'layer = "block_2"\ndepth_m = 0.02', "outside"),
    ('type = "convection"', 'type = "radiation"', "boundary type"),
])
def test_config_mistakes_are_refused(tmp_path, old, new, message):
    with pytest.raises(ValueError, match=message):
        load_run(edited(tmp_path, old, new))


def test_history_refuses_gaps_disorder_and_extrapolation(tmp_path):
    with pytest.raises(ValueError, match="strictly increase"):
        History([0, 2, 1], [1, 2, 3])
    with pytest.raises(ValueError, match="non-finite"):
        History([0, 1], [1, np.nan])
    with pytest.raises(ValueError, match="outside the record"):
        History([0, 1], [1, 2])(1.5)
    f = tmp_path / "d.csv"
    f.write_text("time_s,T1\n0,21\n1,\n2,22\n")
    with pytest.raises(ValueError):
        load_history(f, "time_s", "T1")


def test_run_longer_than_its_driving_record_is_refused():
    st = Stack([Layer("a", AL, 0.01, 4)], [])
    with pytest.raises(ValueError, match="outside the record"):
        simulate(Case(st, FixedTemperature(History([0, 5], [20, 30])), HeatFlux(0), 20.0), 10, 1)


@pytest.mark.parametrize("make", [
    lambda: Layer("a", AL, -0.01),
    lambda: Material("x", 1, 1, 0),
    lambda: Stack([Layer("a", AL, 0.01), Layer("b", AL, 0.01)], []),
    lambda: Stack([Layer("a", AL, 0.01), Layer("b", AL, 0.01)], [-1e-4]),
    lambda: Stack([Layer("a", AL, 0.01), Layer("a", AL, 0.01)], [0.0]),
    lambda: Case(Stack([Layer("a", AL, 0.01)], []), HeatFlux(0), HeatFlux(0), 20.0, side_h=5),
    lambda: simulate(Case(Stack([Layer("a", AL, 0.01)], []), HeatFlux(0), HeatFlux(0), 20.0), 1, 0.3),
])
def test_impossible_inputs_are_refused(make):
    with pytest.raises(ValueError):
        make()


def test_error_estimate_is_close_to_the_true_error(planned):
    from conftest import exact_of
    est = estimate_numerical_error(planned.case, planned.sensors, 60, 0.1)
    s = simulate(planned.case, 60, 0.1)
    exact = exact_of(planned.case)
    for q in planned.sensors:
        i = np.arange(1, 601, 7)
        true = np.abs(q.read(s)[i] - 21 - exact.temperature(
            s.times[i], planned.case.stack.index(q.layer), q.depth, q.time_constant)).max()
        assert est[q.name] == pytest.approx(true, rel=0.15)


def test_command_line_full_then_driven_from_its_own_output(tmp_path):
    """End to end: the full model writes T1 and T2; T1 then drives a second run."""
    full, driven = tmp_path / "full.csv", tmp_path / "driven.csv"
    run = lambda *a: subprocess.run([sys.executable, "-m", "thermoflux", str(PLANNED), *map(str, a)],
                                    check=True, capture_output=True, text=True, cwd=ROOT)
    run("--out", full)
    run("--out", driven, "--drive-csv", full)
    assert full.read_text().startswith("# SIMULATION OUTPUT")
    a = np.loadtxt(full, delimiter=",", skiprows=2)
    b = np.loadtxt(driven, delimiter=",", skiprows=2)
    # T1 in the file carries a 1 s lag. T2 is lagged again on the way out, so
    # compare with the full model's T2 after a second 1 s lag.
    from thermoflux import first_order_lag
    assert np.abs(b[:, 1] - first_order_lag(a[:, 0], a[:, 2], 1.0)).max() < 2e-3


def test_a_channel_asked_for_by_name_must_exist():
    with pytest.raises(ValueError, match="T9"):
        load_recording(ROOT / "examples" / "synthetic_steel_6mm.csv", only=("T9",))
