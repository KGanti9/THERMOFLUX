"""Error budget for the primary fit, a Monte Carlo check of it, and a prediction interval.

    python scripts/study_uncertainty.py     (synthetic data only)
"""
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
from common import (BLUE, FIXED_INPUTS, H_TRUE, LABELS, MUTED, NOISE, ORANGE, R_TRUE, STACKS,
                    SYNTHETIC_NOTE, clean_recording, plt, save_figure, save_result)

from thermoflux import load_run
from thermoflux.driven_model import DrivenModel, Inputs
from thermoflux.estimation import fit_run
from thermoflux.recording import Recording
from thermoflux.uncertainty import budget, shift_per_unit

NOMINAL = Inputs(R=R_TRUE, h_loss=H_TRUE)
DRAWS = 100
REBUILD_SCATTER = 0.20  # assumed, relative, one standard deviation, from build to build


def fixed_for(stack):
    return {k: v for k, v in FIXED_INPUTS.items() if stack != "bare" or not k.endswith("_layer")}


def one_budget(stack):
    run = load_run(STACKS[stack][1])
    data = clean_recording(run)
    res = lambda a, b: (lambda x: DrivenModel(run, a, b).residual(data, x))
    return stack, budget(res("T1", "T2"), NOMINAL, ("R", "h_loss"), fixed_for(stack), NOISE)


def random_truth(rng, stack):
    fixed = fixed_for(stack)
    default = Inputs(1, 1)
    return replace(NOMINAL, **{k: getattr(default, k) + rng.normal(0, s) for k, s in fixed.items()})


def draw(seed):
    """Make data in a world whose fixed inputs differ from the assumed ones; fit as if they did not.

    Then predict the 12.7 mm run of the same world with the assumed inputs.
    """
    rng = np.random.default_rng(seed)
    world = random_truth(rng, "steel_6mm")
    noisy = lambda v: v + rng.normal(0, NOISE, v.size)

    def measured(stack, R):
        run = load_run(STACKS[stack][1])
        T1 = clean_recording(run).channels["T1"]
        base = Recording(np.arange(-10, 1201.0), {"T1": T1}, True)
        model = DrivenModel(run, "T1", "T2", dt=1.0)
        T2 = model.predict(base, replace(world, R=R))
        return model, Recording(base.times, {"T1": noisy(T1), "T2": noisy(T2)}, True), T2

    model, data, _ = measured("steel_6mm", R_TRUE)
    f = fit_run(model, data, NOMINAL)
    R_next = R_TRUE * np.exp(rng.normal(0, REBUILD_SCATTER))
    model, data, T2 = measured("steel_13mm", R_next)
    prediction = model.predict(data, replace(NOMINAL, R=f["R"], h_loss=f["h_loss"]))
    return f["R"] / R_TRUE - 1, prediction - data.channels["T2"]


def main():
    with Pool(4) as pool:
        draws = pool.map_async(draw, range(DRAWS), chunksize=2)
        budgets = dict(pool.map(one_budget, STACKS, chunksize=1))
        draws = draws.get()

    errors = np.array([d[0] for d in draws])
    gap = np.array([d[1] for d in draws])  # predicted minus recorded, each world
    half = 1.96 * gap.std(axis=0)
    linear = budgets["steel_6mm"]["total"]
    out = {
        "note": SYNTHETIC_NOTE,
        "assumed_standard_uncertainties": FIXED_INPUTS,
        "R_budget_percent": {s: {k: 100 * v for k, v in b.items()} for s, b in budgets.items()},
        "monte_carlo_steel_6mm": {
            "draws": DRAWS, "mean_percent": 100 * errors.mean(), "scatter_percent": 100 * errors.std(ddof=1),
            "linear_budget_percent": 100 * linear},
        "prediction_13mm_from_6mm": {
            "rebuild_scatter_in_R": REBUILD_SCATTER,
            "widest_95_half_width_K": half.max(), "at_time_s": float(np.arange(-10, 1201.0)[half.argmax()]),
            "half_width_at_1200s_K": half[-1],
            "median_rmse_K": float(np.median(np.sqrt((gap**2).mean(axis=1))))},
    }
    save_result("uncertainty", out)

    order = sorted((k for k in budgets["steel_6mm"] if k != "total"), key=lambda k: budgets["steel_6mm"][k])
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 4), sharey=True, sharex=True)
    for ax, (stack, b) in zip(axes, budgets.items()):
        v = [100 * b.get(k, 0) for k in order]
        ax.barh(range(len(order)), v, height=0.55, color=BLUE)
        for i, (k, x) in enumerate(zip(order, v)):
            ax.text(x + 0.15, i, f"{x:.1f}" if k in b else "no layer", va="center", fontsize=8, color=MUTED)
        ax.set(title=f"{STACKS[stack][0]}: total {100 * b['total']:.0f}%", xlim=(0, 9)); ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), [LABELS[k] for k in order])
    axes[1].set_xlabel("Standard uncertainty in R from each source (%), synthetic, assumed inputs")
    fig.tight_layout(); save_figure(fig, "fig7_error_budget")

    for s, b in budgets.items(): print(s, {k: round(100 * v, 2) for k, v in b.items()})
    print(out["monte_carlo_steel_6mm"], out["prediction_13mm_from_6mm"], sep="\n")


if __name__ == "__main__":
    main()
