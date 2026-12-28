"""Shared paths, figure style and result files for the study scripts."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
PLANNED = ROOT / "simulations" / "planned_steel_6mm.toml"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 10.5,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False,
})


def save_figure(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_result(name: str, data: dict) -> None:
    """Write numbers to results/<name>.json. Every quoted figure comes from here."""
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=2, default=float) + "\n")


# ---- what every synthetic study assumes (none of it measured)
STACKS = {
    "bare": ("Bare Al on Al", ROOT / "simulations" / "planned_bare.toml"),
    "steel_6mm": ("Steel, 6.35 mm", ROOT / "simulations" / "planned_steel_6mm.toml"),
    "steel_13mm": ("Steel, 12.7 mm", ROOT / "simulations" / "planned_steel_13mm.toml"),
}
R_TRUE, H_TRUE = 3e-4, 2.5  # contact resistance (m2 K/W) and loss (W/m2 K)
FAST, SLOW = 1.0, 4.3  # sensor lags, s
NOISE = 0.05  # K
MID = 0.00635  # sensor depth in its block, m

# Standard uncertainties of everything held fixed in a fit. Judgements, to be
# replaced by measured values. Properties are relative; see materials.toml.
FIXED_INPUTS = {
    "scale_c_block": 0.06, "scale_k_block": 0.07, "scale_c_layer": 0.06, "scale_k_layer": 0.05,
    "depth_shift_in": 0.0005, "depth_shift_out": 0.0005, "offset": 0.03, "gain": 0.003,
    "warm_start": 0.03, "ambient_shift": 0.2, "lag_difference": 0.2, "scan_delay": 0.05,
}
LABELS = {
    "scale_c_block": "Al heat capacity, 6%", "scale_k_block": "Al conductivity, 7%",
    "scale_c_layer": "Steel heat capacity, 6%", "scale_k_layer": "Steel conductivity, 5%",
    "depth_shift_in": "T1 depth, 0.5 mm", "depth_shift_out": "T2 depth, 0.5 mm",
    "offset": "T2 offset, 0.03 K", "gain": "T2 gain, 0.3%", "warm_start": "Block 2 warm start, 0.03 K",
    "ambient_shift": "Room temperature, 0.2 K", "lag_difference": "Lag mismatch, 0.2 s",
    "scan_delay": "Scan delay, 0.05 s", "noise": "Random noise, 0.05 K",
}
SYNTHETIC_NOTE = "SYNTHETIC: computed from exact solutions with assumed inputs. No measurement is involved."


def clean_recording(run, slow_response=None, slow_gain=1.0, t_end=1200):
    """Noise-free T1, T2 (fast) and T3, T5 (slow) for one stack."""
    from thermoflux.synthetic import Probe, exact_recording, first_order
    slow = slow_response or first_order(SLOW)
    return exact_recording(run, {
        "T1": Probe("block_1", MID, first_order(FAST)), "T2": Probe("block_2", MID, first_order(FAST)),
        "T3": Probe("block_1", MID, slow, slow_gain), "T5": Probe("block_2", MID, slow, slow_gain),
    }, t_end)
