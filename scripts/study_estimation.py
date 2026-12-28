"""Can the fit recover a known answer, and which lag correction works best?

    python scripts/study_estimation.py     (about a minute; synthetic data only)
"""
from multiprocessing import Pool

import numpy as np
from common import (BLUE, FAST, H_TRUE, MUTED, NOISE, ORANGE, R_TRUE, SLOW, STACKS, SYNTHETIC_NOTE,
                    clean_recording, plt, save_figure, save_result)

from thermoflux import load_run
from thermoflux.driven_model import DrivenModel, Inputs
from thermoflux.estimation import fit_lag_difference, fit_run
from thermoflux.synthetic import with_noise

START = Inputs(R=2e-4, h_loss=4.0)  # deliberately away from the truth
REPEATS = 40


def percent(R, reference=R_TRUE):
    return 100 * (R / reference - 1)


def corrections(stack):
    """Noise-free, so what remains is bias. The lag is measured on bare aluminium."""
    bare = clean_recording(load_run(STACKS["bare"][1]))
    c = bare.channels
    d = fit_lag_difference(bare.times, c["T2"], c["T5"])[0]
    run = load_run(STACKS[stack][1])
    data = clean_recording(run)
    go = lambda a, b, x=START, names=("R", "h_loss"): fit_run(DrivenModel(run, a, b), data, x, names)
    both = go("T1", "T5", names=("R", "h_loss", "lag_difference"))
    return stack, {
        "fast pair (reference)": percent(go("T1", "T2")["R"]),
        "lag ignored, T1 with T5": percent(go("T1", "T5")["R"]),
        "lag ignored, T3 with T2": percent(go("T3", "T2")["R"]),
        "matched slow pair": percent(go("T3", "T5")["R"]),
        "lag measured on bare Al": percent(go("T1", "T5", Inputs(2e-4, 4.0, lag_difference=d))["R"]),
        "lag fitted with R": percent(both["R"]),
        "lag fitted with R: lag found (s)": both["lag_difference"],
        "lag measured on bare Al: lag found (s)": d,
    }


def noisy(job):
    """One noisy repeat: does the quoted standard error describe the real scatter?"""
    stack, names, output, seed = job
    run = load_run(STACKS[stack][1])
    data = with_noise(clean_recording(run), NOISE, np.random.default_rng(seed))
    f = fit_run(DrivenModel(run, "T1", output, dt=1.0), data, START, names)
    return stack, len(names), percent(f["R"]), 100 * f.standard_error["R"]


def main():
    fits = [(("R", "h_loss"), "T2"), (("R", "h_loss", "lag_difference"), "T5")]
    jobs = [(s, n, o, 100 + i) for s in ("bare", "steel_6mm") for n, o in fits for i in range(REPEATS)]
    with Pool(4) as pool:
        bias = pool.map_async(corrections, STACKS, chunksize=1)
        scatter = pool.map(noisy, jobs, chunksize=4)
        bias = dict(bias.get())

    noise = {}
    for stack in ("bare", "steel_6mm"):
        for n, label in ((2, "R and loss"), (3, "R, loss and lag")):
            rows = np.array([(e, se) for s, k, e, se in scatter if s == stack and k == n])
            noise[f"{stack}: {label}"] = {
                "mean_error_percent": rows[:, 0].mean(), "scatter_percent": rows[:, 0].std(ddof=1),
                "quoted_standard_error_percent": rows[:, 1].mean(),
                "within_2_standard_errors": float(np.mean(np.abs(rows[:, 0]) < 2 * rows[:, 1])),
            }
    save_result("estimation", {
        "note": SYNTHETIC_NOTE, "true_R_m2K_W": R_TRUE, "true_loss_W_m2K": H_TRUE,
        "lags_s": [FAST, SLOW], "error_in_R_percent": bias,
        "noise_K": NOISE, "repeats": REPEATS, "with_noise": noise})

    names = ["lag ignored, T1 with T5", "lag ignored, T3 with T2", "matched slow pair",
             "lag measured on bare Al", "lag fitted with R"]
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.9), sharey=True, sharex=True)
    for ax, (key, (title, _)) in zip(axes, STACKS.items()):
        v = [bias[key][n] for n in names]
        ax.barh(range(5), v, height=0.5, color=[ORANGE, ORANGE, BLUE, BLUE, BLUE])  # orange: uncorrected
        for i, x in enumerate(v):
            ax.text(x + (1.5 if x >= 0 else -1.5), i, f"{x:+.1f}%" if abs(x) >= 0.05 else "0.0%", va="center",
                    ha="left" if x >= 0 else "right", fontsize=8.5)
        ax.axvline(0, color=MUTED, lw=1); ax.set(title=title, xlim=(-80, 80)); ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(5), names); axes[0].invert_yaxis()
    axes[1].set_xlabel("Error in fitted contact resistance (%), synthetic, no noise")
    fig.tight_layout(); save_figure(fig, "fig4_lag_corrections")
    for k, v in bias.items(): print(k, {a: round(b, 2) for a, b in v.items()})
    for k, v in noise.items(): print(k, {a: round(b, 2) for a, b in v.items()})


if __name__ == "__main__":
    main()
