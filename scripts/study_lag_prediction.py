"""Could the planned lag-prediction test fail when it should, and pass when it should?

    python scripts/study_lag_prediction.py     (about 5 minutes on 4 cores; synthetic data only)

Each virtual campaign follows the plan: measure the lag difference on two bare
aluminium runs, freeze the prediction for 12.7 mm steel, then fit three steel runs
with fast-fast and fast-slow sensor pairs. Sensor depths, gains, contact resistance
and noise are drawn at random. The analysis is never told what was drawn.
"""
import warnings
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
from common import (BLUE, FAST, H_TRUE, MID, MUTED, NOISE, ORANGE, R_TRUE, SLOW, STACKS,
                    SYNTHETIC_NOTE, plt, save_figure, save_result)

from thermoflux import load_run
from thermoflux.driven_model import DrivenModel, Inputs
from thermoflux.estimation import fit_lag_difference, fit_run
from thermoflux.lag_prediction import (decide, delays, predict_change, ratio_change,
                                       with_contact_resistance)
from thermoflux.synthetic import Probe, exact_recording, first_order, two_paths, with_noise

warnings.filterwarnings("ignore")
DEPTH_SD, GAIN_SD, REBUILD_SD = 0.0005, 0.003, 0.20
LAGS = np.array([1.5, 2.5, 3.5, 4.5, 6.0])  # grid on which predictions are tabulated
TARGET = "steel_13mm"

# name: (response on bare aluminium, response in the steel stack, gain of the slow pair)
SENSORS = {
    "First-order, as assumed": (first_order(SLOW), first_order(SLOW), 1.0),
    "Half the signal arrives early": (two_paths(SLOW, 1.0, 0.5),) * 2 + (1.0,),
    "Slow probes read 2% low": (first_order(SLOW), first_order(SLOW), 0.98),
    "Lag 40% shorter in the second stack": (first_order(SLOW), first_order(FAST + 0.6 * (SLOW - FAST)), 1.0),
    "Slow probes read 1% low (the check's limit)": (first_order(SLOW), first_order(SLOW), 0.99),
    "Slow probes read 1% high (the check's limit)": (first_order(SLOW), first_order(SLOW), 1.01),
}


def predictions(job):
    pair, d = job
    run = load_run(STACKS[TARGET][1])
    return predict_change(run, *pair, R_TRUE, d if pair[0] == "T1" else -d)


def campaign(job):
    """Returns measured / predicted change in R for the two mismatched pairs, and the lag-fit RMSE."""
    name, seed, table = job
    rng = np.random.default_rng(seed)
    on_bare, on_steel, slow_gain = SENSORS[name]
    depth = {n: MID + rng.normal(0, DEPTH_SD) for n in ("T1", "T2", "T3", "T5")}
    gain = {n: 1 + rng.normal(0, GAIN_SD) for n in depth}

    def record(stack, R, slow):
        run = with_contact_resistance(load_run(STACKS[stack][1]), "T1", R)
        probes = {n: Probe(b, depth[n], first_order(FAST) if fast else slow, gain[n] * (1 if fast else slow_gain))
                  for n, b, fast in (("T1", "block_1", 1), ("T2", "block_2", 1), ("T3", "block_1", 0), ("T5", "block_2", 0))}
        return with_noise(exact_recording(run, probes, 1200), NOISE, rng)

    scatter = lambda: R_TRUE * np.exp(rng.normal(0, REBUILD_SD))
    pilots = [record("bare", scatter(), on_bare) for _ in range(2)]
    lag = {}
    for a, b in (("T1", "T3"), ("T2", "T5")):
        fits = [fit_lag_difference(p.times, p.channels[a], p.channels[b]) for p in pilots]
        lag[b] = (np.mean([f[0] for f in fits]), max(f[2] for f in fits))

    run = load_run(STACKS[TARGET][1])
    changes = {("T1", "T5"): [], ("T3", "T2"): []}
    relative = {k: [] for k in changes}
    for _ in range(3):
        data = record(TARGET, scatter(), on_steel)
        go = lambda a, b: fit_run(DrivenModel(run, a, b, dt=1.0), data, Inputs(R_TRUE, H_TRUE))["R"]
        reference = go("T1", "T2")
        for pair in changes:
            change = go(*pair) - reference
            changes[pair].append(change)
            relative[pair].append(change / reference)
    absolute_ratio, relative_ratio = [], []
    for pair, slow in ((("T1", "T5"), "T5"), (("T3", "T2"), "T3")):
        expected = np.interp(lag[slow][0], LAGS, table[pair])
        absolute_ratio.append(np.mean(changes[pair]) / expected)
        relative_ratio.append(np.mean(relative[pair]) / (expected / R_TRUE))
    return name, np.mean(absolute_ratio), np.mean(relative_ratio), max(v[1] for v in lag.values())


def main():
    pairs = [("T1", "T5"), ("T3", "T2")]
    counts = dict(zip(SENSORS, (40, 16, 16, 16, 16, 16)))
    with Pool(4) as pool:
        flat = pool.map(predictions, [(p, d) for p in pairs for d in LAGS], chunksize=1)
        table = {p: np.array(flat[i * len(LAGS):(i + 1) * len(LAGS)]) for i, p in enumerate(pairs)}
        jobs = [(n, 1000 * k + i, table) for k, n in enumerate(SENSORS) for i in range(counts[n])]
        rows = pool.map(campaign, jobs, chunksize=1)

    got = {n: np.array([r[1:] for r in rows if r[0] == n]) for n in SENSORS}
    # The uncertainty an analyst would quote: the spread when the assumptions hold.
    u_abs, u_rel = got["First-order, as assumed"][:, :2].std(axis=0, ddof=1)
    out = {"note": SYNTHETIC_NOTE, "target": TARGET, "standard_uncertainty_of_ratio": {
        "from the change in R itself": u_abs, "from the change relative to R": u_rel}, "cases": {}}
    for n, v in got.items():
        verdicts = [decide(x, u_abs) for x in v[:, 0]]
        out["cases"][n] = {
            "campaigns": len(v), "mean_ratio": v[:, 0].mean(), "scatter": v[:, 0].std(ddof=1),
            **{k: verdicts.count(k) / len(v) for k in ("supported", "inconclusive", "rejected")},
            "mean_rmse_of_lag_fit_K": v[:, 2].mean()}

    # The one-line ratio and its rival against the full model, no noise.
    out["one_line_ratio"] = {"lag_difference_s": SLOW - FAST, "stacks": {}}
    for s, (title, path) in STACKS.items():
        run = load_run(path)
        full = predict_change(run, "T1", "T5", R_TRUE, SLOW - FAST)
        _, contacts, whole = delays(run, "T1", "T5", R_TRUE)
        out["one_line_ratio"]["stacks"][s] = {
            "contact_delay_s": contacts, "whole_delay_s": whole, "full_model_percent": 100 * full / R_TRUE,
            "ratio_percent": 100 * ratio_change(run, "T1", "T5", SLOW - FAST) / R_TRUE,
            "rival_percent": 100 * (SLOW - FAST) / whole,
            "change_if_R_is_20_percent_higher": {
                "absolute": predict_change(run, "T1", "T5", 1.2 * R_TRUE, SLOW - FAST) / full - 1,
                "relative": predict_change(run, "T1", "T5", 1.2 * R_TRUE, SLOW - FAST) / 1.2 / full - 1}}
    save_result("lag_prediction", out)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.axvspan(0.75, 1.25, color="#efefef", zorder=0); ax.axvline(1, color=MUTED, lw=1)
    for i, (n, v) in enumerate(got.items()):
        jitter = np.linspace(-0.22, 0.22, len(v))
        ax.plot(v[:, 0], i + jitter, "o", ms=5, color=BLUE, mec="white", mew=0.6)
    ax.set_yticks(range(len(got)), list(got)); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.errorbar([1.0], [-0.55], xerr=1.96 * u_abs, color=ORANGE, capsize=4, lw=2)
    ax.text(1 + 2.2 * u_abs, -0.55, "95% interval of one campaign", va="center", fontsize=8.5, color=MUTED)
    ax.set(xlabel="Measured ÷ predicted change in R, 12.7 mm steel. Grey: pass band. Each dot: one synthetic campaign.")
    save_figure(fig, "fig8_lag_prediction")
    for k, v in out["cases"].items(): print(k, {a: round(float(b), 3) for a, b in v.items()})
    print(u_abs, u_rel); print(out["one_line_ratio"])


if __name__ == "__main__":
    main()
