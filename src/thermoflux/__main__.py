"""Run a case file:  python -m thermoflux simulations/planned_steel_6mm.toml --out run.csv

With --drive-csv, a recorded temperature replaces everything above one sensor.
"""
from __future__ import annotations

import argparse
import csv
import logging

import numpy as np

from .config import load_history, load_run
from .sensors import estimate_numerical_error
from .solver import driven_below, simulate


def main() -> None:
    p = argparse.ArgumentParser(prog="thermoflux", description=__doc__)
    p.add_argument("case")
    p.add_argument("--out", required=True, help="CSV of predicted sensor readings")
    p.add_argument("--drive-csv", help="recorded history that drives the model")
    p.add_argument("--drive-sensor", default="T1", help="sensor (and CSV column) that drives it")
    p.add_argument("--time-column", default="time_s")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    run = load_run(a.case)
    case, sensors = run.case, run.sensors
    if a.drive_csv:
        by_name = {s.name: s for s in sensors}
        if a.drive_sensor not in by_name:
            p.error(f"no sensor '{a.drive_sensor}' in the case")
        d = by_name[a.drive_sensor]
        history = load_history(a.drive_csv, a.time_column, d.name)
        case = driven_below(case, d.layer, d.depth, history)
        # Keep sensors in lower layers; those at or above the plane are not modelled.
        remaining = [layer.name for layer in case.stack.layers[1:]]
        sensors = [s for s in sensors if s.layer in remaining]

    solution = simulate(case, run.t_end, run.dt)
    readings = [s.read(solution) for s in sensors]
    with open(a.out, "w", newline="") as f:
        f.write("# SIMULATION OUTPUT, not a measurement\n")
        w = csv.writer(f)
        w.writerow(["time_s"] + [s.name for s in sensors])
        for row in np.column_stack([solution.times] + readings):
            w.writerow([f"{v:.6f}" for v in row])

    moved = np.abs(solution.heat_in).max()
    print(run.title)
    print(f"energy residual: {np.abs(solution.energy_residual).max():.1e} J/m2 "
          f"(largest heat crossing a boundary: {moved:.3g} J/m2)")
    for name, e in estimate_numerical_error(case, sensors, run.t_end, run.dt).items():
        print(f"estimated numerical error at {name}: {e:.1e} K")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
