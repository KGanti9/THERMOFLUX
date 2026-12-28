"""What can one run determine, and what needs a second stack?

    python scripts/study_identifiability.py     (synthetic data only)
"""
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
from common import (AQUA, BLUE, H_TRUE, MUTED, NOISE, ORANGE, R_TRUE, STACKS, SYNTHETIC_NOTE,
                    clean_recording, plt, save_figure, save_result)

from thermoflux import load_run
from thermoflux.driven_model import DrivenModel, Inputs
from thermoflux.estimation import POSITIVE, fit, jacobian
from thermoflux.identifiability import analyse

TRUE = Inputs(R=R_TRUE, h_loss=H_TRUE)
SETS = {
    "R, loss": ("R", "h_loss"),
    "R, loss, lag": ("R", "h_loss", "lag_difference"),
    "R, loss, layer k": ("R", "h_loss", "scale_k_layer"),
    "R, loss, layer k and c": ("R", "h_loss", "scale_k_layer", "scale_c_layer"),
    "R, loss, block c": ("R", "h_loss", "scale_c_block"),
    "R, loss, T2 depth": ("R", "h_loss", "depth_shift_out"),
}
ALL = ("R", "h_loss", "lag_difference", "scale_k_layer", "scale_c_layer", "scale_c_block", "depth_shift_out")


def sensitivities(stack):
    run = load_run(STACKS[stack][1])
    data = clean_recording(run)
    names = tuple(n for n in ALL if stack != "bare" or not n.endswith("_layer"))
    return stack, data.times, names, jacobian(lambda x: DrivenModel(run, "T1", "T2").residual(data, x), TRUE, names)


def profile_point(job):
    """Best RMSE with R held, refitting loss alone or loss and layer conductivity."""
    stack, others, factor = job
    run = load_run(STACKS[stack][1])
    data = clean_recording(run)
    model = DrivenModel(run, "T1", "T2")
    f = fit(lambda x: model.residual(data, x), replace(TRUE, R=R_TRUE * factor), others)
    return f.rmse


def report(J, names, wanted):
    a = analyse(J[:, [names.index(n) for n in wanted]], wanted, NOISE)
    worst = a.correlation - np.eye(len(wanted))
    i, j = np.unravel_index(np.abs(worst).argmax(), worst.shape)
    return {
        "standard_error": {n: (100 * s if n in POSITIVE else s) for n, s in a.standard_error.items()},
        "R_error_if_rest_known_percent": 100 * a.alone["R"],
        "largest_correlation": [wanted[i], wanted[j], float(worst[i, j])],
        "condition_number": a.condition,
    }


def main():
    factors = np.array([0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.4])
    others = {"loss refitted": ("h_loss",), "loss and steel k refitted": ("h_loss", "scale_k_layer")}
    jobs = [("steel_6mm", o, f) for o in others.values() for f in factors]
    with Pool(4) as pool:
        profile = pool.map_async(profile_point, jobs, chunksize=1)
        S = {s: (t, n, J) for s, t, n, J in pool.map(sensitivities, STACKS, chunksize=1)}
        profile = np.array(profile.get()).reshape(len(others), -1)

    out = {"note": SYNTHETIC_NOTE, "noise_K": NOISE,
           "units": "standard errors in percent, except lag_difference (s) and depth (m)", "single_run": {}}
    for stack, (t, names, J) in S.items():
        out["single_run"][stack] = {
            label: report(J, names, w) for label, w in SETS.items() if set(w) <= set(names)}

    # Two steel thicknesses together: same R, steel k and c; a separate loss for each run.
    def joint(wanted):
        (_, n1, J1), (_, n2, J2) = S["steel_6mm"], S["steel_13mm"]
        shared = [w for w in wanted if w != "h_loss"]
        zero = np.zeros((J1.shape[0], 1))
        cols = [np.vstack([J1[:, [n1.index(w)]], J2[:, [n2.index(w)]]]) for w in shared]
        cols += [np.vstack([J1[:, [n1.index("h_loss")]], zero]), np.vstack([zero, J2[:, [n2.index("h_loss")]]])]
        names = tuple(shared) + ("h_loss", "h_loss (second run)")
        a = analyse(np.hstack(cols), names, NOISE)
        return {"R_standard_error_percent": 100 * a.standard_error["R"], "condition_number": a.condition}

    out["two_thicknesses"] = {k: joint(SETS[k]) for k in ("R, loss", "R, loss, layer k", "R, loss, layer k and c")}
    out["profile"] = {"R_over_true": factors, "rmse_K": dict(zip(others, profile))}
    out["profile"]["R_over_true"] = list(factors)
    out["profile"]["rmse_K"] = {k: list(v) for k, v in zip(others, profile)}
    save_result("identifiability", out)

    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.2), sharey=True)
    lines = [("R", "R, 10%", 0.1, BLUE), ("h_loss", "loss, 10%", 0.1, ORANGE), ("lag_difference", "lag, 0.5 s", 0.5, AQUA)]
    for ax, (stack, (t, names, J)) in zip(axes, S.items()):
        for n, label, amount, colour in lines:
            ax.plot(t, amount * J[:, names.index(n)], color=colour, label=label)
        ax.axhspan(-NOISE, NOISE, color="#efefef", zorder=0)
        ax.set_xlim(0, 300)
        ax.set(title=STACKS[stack][0])
    axes[0].set_ylabel("Change in T2 (K)"); axes[1].set_xlabel("Time since contact (s). Grey band: assumed noise, ±0.05 K. Synthetic.")
    axes[2].legend(loc="lower right"); fig.tight_layout(); save_figure(fig, "fig5_sensitivity")

    fig, ax = plt.subplots(figsize=(6, 3.4))
    for (label, _), row, colour, mark in zip(others.items(), profile, (BLUE, ORANGE), "os"):
        ax.plot(factors, 1000 * row, mark + "-", color=colour, label=label)
    ax.axhline(1000 * NOISE, color=MUTED, lw=1.2, ls="--"); ax.text(1.0, 1000 * NOISE + 3, "assumed noise", color=MUTED, fontsize=9, ha="center")
    ax.set(xlabel="Contact resistance held at (fraction of true value)", ylabel="Best RMSE (mK)", ylim=(0, 190),
           title="Steel, 6.35 mm: how sharply one run fixes R (synthetic)")
    ax.legend(loc="upper center"); save_figure(fig, "fig6_profile")

    for s, d in out["single_run"].items():
        for k, v in d.items():
            print(f"{s:10s} {k:24s} R se {v['standard_error']['R']:.2f}%  alone {v['R_error_if_rest_known_percent']:.2f}%  corr {v['largest_correlation'][0]}/{v['largest_correlation'][1]} {v['largest_correlation'][2]:+.3f}  cond {v['condition_number']:.0f}")
    print(out["two_thicknesses"]); print(np.round(1000 * profile, 2))


if __name__ == "__main__":
    main()
