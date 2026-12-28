"""The main test, in two steps that cannot be run in the wrong order by accident.

freeze:  uses only what the plan allows before a prediction is made
           bare-aluminium pilots   all four sensors   -> lag differences
           6.35 mm steel runs      T1 and T2 only     -> contact resistance
         and writes the predicted changes in R to a file it will not overwrite.
compare: refuses to run without that file, and refuses if a file used for the
         prediction has changed. Only then are T3 and T5 of the 6.35 mm runs, and
         any 12.7 mm run, opened.

This guards against accidents, not against someone who deletes the file. For
stronger evidence, commit the frozen file to a public repository before the
12.7 mm runs are recorded.
"""
from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import Run, load_run
from .driven_model import DrivenModel, Inputs
from .estimation import fit_lag_difference, fit_run
from .lag_prediction import decide, predict_change
from .recording import Recording, load_recording
from .uncertainty import shift_per_unit

FAST = ("T1", "T2")
NEIGHBOURS = {"block_1": ("T1", "T3"), "block_2": ("T2", "T5")}  # (fast, slow) side by side
PAIRS = {"T1 with T5": ("T1", "T5"), "T3 with T2": ("T3", "T2")}  # the mismatched pairs
GAIN_LIMIT = 0.01  # largest acceptable |slow/fast - 1| at the end of a run
MAX_PILOTS = 2


@dataclass(frozen=True)
class Entry:
    path: Path
    contact_at: float  # s, in the file's own time


@dataclass(frozen=True)
class Campaign:
    """Which recordings exist and what each may be used for."""

    cases: dict[str, Run]  # "bare", "calibration", "held_out"
    runs: dict[str, list[Entry]]
    offsets: dict[str, float]  # K, from the bath or the null test
    depth_uncertainty: float  # m, standard, for each sensor
    gain_uncertainty: float  # relative, standard, for each sensor


def load_campaign(path: str | Path) -> Campaign:
    path = Path(path)
    with open(path, "rb") as f:
        c = tomllib.load(f)
    roles = ("bare", "calibration", "held_out")
    runs = {r: [Entry(path.parent / e["file"], e["contact_at_s"]) for e in c.get(r, {}).get("runs", [])]
            for r in roles}
    if not 1 <= len(runs["bare"]) <= MAX_PILOTS:
        raise ValueError(f"the lag must come from the first {MAX_PILOTS} bare-aluminium runs, "
                         f"got {len(runs['bare'])}")
    if not runs["calibration"]:
        raise ValueError("at least one calibration run is needed to estimate R")
    names = [e.path.resolve() for r in roles for e in runs[r]]
    if len(set(names)) != len(names):
        raise ValueError("the same recording is listed twice")
    return Campaign({r: load_run(path.parent / c[r]["case"]) for r in roles}, runs, c["offsets_K"],
                    c["sensor_depth_uncertainty_m"], c["sensor_gain_uncertainty"])


def _open(campaign: Campaign, entry: Entry, only: tuple[str, ...]) -> Recording:
    data = load_recording(entry.path, only)
    data = data.corrected({n: v for n, v in campaign.offsets.items() if n in only})
    return replace(data, times=data.times - entry.contact_at)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def end_of_run_gain(data: Recording, fast: str, slow: str, room: float, window: float = 300.0) -> tuple[float, float]:
    """(slow rise / fast rise - 1, rise in K) over the last `window` seconds.

    By then the block changes slowly, so lag hardly matters, and two sensors in the
    same block should agree. A shortfall points to heat lost along the slow probe,
    which the lag test would otherwise mistake for lag.
    """
    late = data.times >= data.times[-1] - window
    rise = float(data.channels[fast][late].mean() - room)
    if rise < 1.0:
        raise ValueError(f"{fast} is only {rise:.2f} K above room: too little to judge a gain")
    return float(data.channels[slow][late].mean() - room) / rise - 1, rise


def freeze(campaign: Campaign, out: str | Path) -> dict:
    """Measure the lag and R, predict the changes in R, and save them once."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already holds a frozen prediction and will not be overwritten")

    everything = FAST + tuple(s for _, s in NEIGHBOURS.values())
    pilots = [_open(campaign, e, everything) for e in campaign.runs["bare"]]
    lag = {}
    for fast, slow in NEIGHBOURS.values():
        fits = [fit_lag_difference(p.times, p.channels[fast], p.channels[slow]) for p in pilots]
        d = [f[0] for f in fits]
        noise = np.sqrt(sum(f[1] ** 2 for f in fits)) / len(fits)
        repeat = abs(d[0] - d[1]) / 2 if len(d) == 2 else 0.0
        lag[slow] = {"value_s": float(np.mean(d)), "standard_uncertainty_s": float(max(noise, repeat)),
                     "fit_rmse_K": float(max(f[2] for f in fits))}

    case = campaign.cases["calibration"]
    data = [_open(campaign, e, FAST) for e in campaign.runs["calibration"]]
    fits = [fit_run(DrivenModel(case, *FAST), r, _start(case)) for r in data]
    # A fast probe reading a fraction of a percent off can hide the small heat loss, so a fit
    # that ends at zero loss is recorded, not refused: R hardly depends on it.
    zero_loss = [f.at_limit == ("h_loss",) and f["h_loss"] < 1 for f in fits]
    if any(f.at_limit and not zero for f, zero in zip(fits, zero_loss)):
        raise RuntimeError("a calibration fit ran into a search limit; do not freeze a prediction")
    R = float(np.mean([f["R"] for f in fits]))

    predicted = {}
    for role in ("calibration", "held_out"):
        predicted[role] = {}
        for label, (driver, output) in PAIRS.items():
            slow_drives = driver == "T3"
            d = lag["T3" if slow_drives else "T5"]["value_s"] * (-1 if slow_drives else 1)
            predicted[role][label] = predict_change(campaign.cases[role], driver, output, R, d)

    used = [e.path for r in ("bare", "calibration") for e in campaign.runs[r]]
    result = {
        "what": "Predicted change in fitted R (m2 K/W) if the slow sensor's extra lag is ignored",
        "synthetic": any(r.synthetic for r in pilots + data),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lag_difference": lag, "R_m2K_W": R, "R_each_run": [float(f["R"]) for f in fits],
        "heat_loss_fitted_as_zero": zero_loss,
        "predicted_change": predicted,
        "pass_band": [0.75, 1.25],
        "files_used": {p.name: _digest(p) for p in used},
    }
    with open(out, "x") as f:  # "x": fail if it appeared meanwhile
        json.dump(result, f, indent=2)
    return result


def _start(run: Run) -> Inputs:
    return Inputs(R=3e-4, h_loss=run.case.bottom.h)


def compare(campaign: Campaign, frozen: str | Path) -> dict:
    """Open the withheld data and judge the frozen prediction."""
    frozen = Path(frozen)
    if not frozen.exists():
        raise FileNotFoundError(f"no frozen prediction at {frozen}: run the freeze step first")
    prediction = json.loads(frozen.read_text())
    now = {e.path.name: _digest(e.path) for r in ("bare", "calibration") for e in campaign.runs[r]}
    if now != prediction["files_used"]:
        raise RuntimeError("the recordings used for the prediction have changed since it was frozen")

    everything = FAST + tuple(s for _, s in NEIGHBOURS.values())
    result = {"frozen_at_utc": prediction["frozen_at_utc"], "synthetic": prediction["synthetic"]}
    for role in ("calibration", "held_out"):
        if not campaign.runs[role]:
            continue
        case = campaign.cases[role]
        changes = {label: [] for label in PAIRS}
        runs = []
        for entry in campaign.runs[role]:
            data = _open(campaign, entry, everything)
            result["synthetic"] = result["synthetic"] or data.synthetic
            go = lambda pair: fit_run(DrivenModel(case, *pair), data, _start(case))
            reference = go(FAST)
            fits = {label: go(pair) for label, pair in PAIRS.items()}
            for label, f in fits.items():
                changes[label].append(f["R"] - reference["R"])
            room = case.case.ambient
            gain = {b: end_of_run_gain(data, *pair, room) for b, pair in NEIGHBOURS.items()}
            runs.append({
                "file": entry.path.name, "R_fast_pair": reference["R"],
                "neighbouring_residual_correlation": reference.autocorrelation,
                "slow_minus_fast_gain": {b: g for b, (g, _) in gain.items()},
                "gain_within_limit": all(abs(g) <= GAIN_LIMIT for g, _ in gain.values()),
                "fits_at_limit": sorted({n for f in (reference, *fits.values()) for n in f.at_limit}),
            })
        ratio, u = _ratio(campaign, role, data, changes, prediction)
        result[role] = {
            "runs": runs, "measured_change": {k: float(np.mean(v)) for k, v in changes.items()},
            "measured_over_predicted": ratio, "standard_uncertainty": u,
            "interval_95": [ratio - 1.96 * u, ratio + 1.96 * u],
            "gain_check_passed": all(r["gain_within_limit"] for r in runs),
            "verdict": decide(ratio, u, *prediction["pass_band"]),
        }
    return result


def _ratio(campaign, role, data, changes, prediction) -> tuple[float, float]:
    """Mean measured/predicted over both pairs, and its standard uncertainty.

    Sources: run-to-run scatter, the lag measurement, and the position and gain of
    all four sensors, which stay fitted and so do not average out over runs.
    """
    expected = prediction["predicted_change"][role]
    ratio = float(np.mean([np.mean(changes[k]) / expected[k] for k in PAIRS]))

    each_run = np.mean([np.array(changes[k]) / expected[k] for k in PAIRS], axis=0)
    scatter = each_run.std(ddof=1) / np.sqrt(each_run.size) if each_run.size > 1 else 0.0
    lag = np.mean([l["standard_uncertainty_s"] / l["value_s"] for l in prediction["lag_difference"].values()])

    # Change in R per unit error of each sensor, found once with the fast pair.
    case = campaign.cases[role]
    x = replace(_start(case), R=prediction["R_m2K_W"])
    per_unit = shift_per_unit(lambda v: DrivenModel(case, *FAST).residual(data, v), x, ("R", "h_loss"),
                              ("depth_shift_in", "depth_shift_out", "gain"))[0] * x.R
    # A depth error enters each mismatched pair through the slow sensor and the
    # reference through the fast one, with opposite signs in the two pairs. The
    # mean of the two ratios therefore carries every sensor with weight 1/2.
    size = np.mean([abs(expected[k]) for k in PAIRS])
    depth = campaign.depth_uncertainty * np.sqrt(2 * per_unit[0] ** 2 + 2 * per_unit[1] ** 2)
    gain = campaign.gain_uncertainty * np.sqrt(4 * per_unit[2] ** 2)
    sensors = np.hypot(depth, gain) / 2 / size
    return ratio, float(np.sqrt(scatter**2 + lag**2 + sensors**2))
