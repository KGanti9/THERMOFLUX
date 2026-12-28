"""Fit contact resistance and heat loss to one recorded run.

    python scripts/fit_recording.py simulations/planned_steel_6mm.toml examples/synthetic_steel_6mm.csv

Times in the file are measured from contact unless --contact-at says otherwise.
Offsets from the bath or null test: --offsets T1=0.04 T2=-0.02
"""
import argparse
from pathlib import Path

import numpy as np

from thermoflux import load_run
from thermoflux.driven_model import DrivenModel, Inputs
from thermoflux.estimation import fit
from thermoflux.recording import load_recording


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("case", type=Path)
    p.add_argument("recording", type=Path)
    p.add_argument("--driver", default="T1")
    p.add_argument("--output", default="T2")
    p.add_argument("--lag-difference", type=float, default=0.0, help="output sensor's lag minus driver's, s")
    p.add_argument("--contact-at", type=float, default=0.0, help="time of contact in the file, s")
    p.add_argument("--offsets", nargs="*", default=[], metavar="NAME=K")
    a = p.parse_args()

    run = load_run(a.case)
    data = load_recording(a.recording).corrected(
        {n: float(v) for n, v in (o.split("=") for o in a.offsets)})
    model = DrivenModel(run, a.driver, a.output)
    start = Inputs(R=3e-4, h_loss=2.5, lag_difference=a.lag_difference)
    names = ("R", "h_loss")

    before = data.times < a.contact_at
    if before.sum() >= 5:
        gap = data.channels[a.driver][before].mean() - data.channels[a.output][before].mean()
        room = data.channels[a.driver][before].mean() - run.case.initial[run.sensors[0].layer]
        print(f"before contact: {a.driver} - {a.output} = {gap:+.3f} K; "
              f"{a.driver} - start temperature in case file = {room:+.3f} K")
        if abs(gap) > 0.05:
            print("  WARNING: more than 0.05 K apart. The stack may not have started uniform.")

    f = fit(lambda x: model.residual(data, x), start, names)
    kind = "SYNTHETIC data" if data.synthetic else "recorded data"
    print(f"{run.title}\n{kind}, {data.times.size} samples, {a.driver} drives {a.output}")
    print(f"R      = {f['R']:.3e} m2 K/W per contact  (noise-only standard error {100 * f.standard_error['R']:.1f}%)")
    print(f"h_loss = {f['h_loss']:.2f} W/m2K              (noise-only standard error {100 * f.standard_error['h_loss']:.1f}%)")
    print(f"RMSE {f.rmse:.3f} K, neighbouring residuals correlate at {f.autocorrelation:+.2f} (near 0 is good)")
    if f.at_limit:
        print(f"WARNING: {f.at_limit} ran into a search limit. Do not use this fit.")

    print("Does R depend on when the fit starts? It should not.")
    for late in (3, 6, 12, 20):
        g = fit(lambda x: model.residual(data, x), start, names, skip=data.times < a.contact_at + late)
        print(f"  from {late:2d} s after contact: R = {g['R']:.3e} ({100 * (g['R'] / f['R'] - 1):+.1f}%)")


if __name__ == "__main__":
    main()
