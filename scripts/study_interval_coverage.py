"""Is the interval quoted by the lag test honest? Runs the real freeze/compare code on files.

    python scripts/study_interval_coverage.py     (about 4 minutes on 4 cores; synthetic data only)

Every sensor is first order, as assumed, so the right answer is a ratio near 1. Depths,
gains, contact resistance and noise are drawn at random with the stated uncertainties.
"""
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from common import FAST, MID, NOISE, R_TRUE, SLOW, STACKS, SYNTHETIC_NOTE, save_result

from thermoflux import load_run
from thermoflux.lag_prediction import with_contact_resistance
from thermoflux.lag_test import Campaign, Entry, compare, freeze
from thermoflux.synthetic import Probe, exact_recording, first_order, with_noise

DEPTH_SD, GAIN_SD, REBUILD_SD, CAMPAIGNS = 0.0005, 0.003, 0.20, 24


def one(seed):
    rng = np.random.default_rng(seed)
    probes = {n: Probe(b, MID + rng.normal(0, DEPTH_SD), first_order(lag), 1 + rng.normal(0, GAIN_SD))
              for n, b, lag in (("T1", "block_1", FAST), ("T2", "block_2", FAST),
                                ("T3", "block_1", SLOW), ("T5", "block_2", SLOW))}
    with tempfile.TemporaryDirectory() as d:
        runs = {}
        for role, stack, count in (("bare", "bare", 2), ("calibration", "steel_6mm", 2), ("held_out", "steel_13mm", 3)):
            runs[role] = []
            for i in range(count):
                run = with_contact_resistance(load_run(STACKS[stack][1]), "T1", R_TRUE * np.exp(rng.normal(0, REBUILD_SD)))
                path = Path(d) / f"{role}{i}.csv"
                with_noise(exact_recording(run, probes, 1200), NOISE, rng).save(path)
                runs[role].append(Entry(path, 0.0))
        cases = {r: load_run(STACKS[s][1]) for r, s in (("bare", "bare"), ("calibration", "steel_6mm"), ("held_out", "steel_13mm"))}
        campaign = Campaign(cases, runs, {}, DEPTH_SD, GAIN_SD)
        freeze(campaign, Path(d) / "p.json")
        r = compare(campaign, Path(d) / "p.json")
    return [(r[k]["measured_over_predicted"], r[k]["standard_uncertainty"], r[k]["verdict"], r[k]["gain_check_passed"])
            for k in ("calibration", "held_out")]


def main():
    with Pool(4) as pool:
        rows = pool.map(one, range(500, 500 + CAMPAIGNS), chunksize=1)
    out = {"note": SYNTHETIC_NOTE, "campaigns": CAMPAIGNS}
    for i, role in enumerate(("6.35 mm steel", "12.7 mm steel, held out")):
        x, u = (np.array([r[i][j] for r in rows]) for j in (0, 1))
        verdicts = [r[i][2] for r in rows]
        out[role] = {"mean_ratio": x.mean(), "scatter": x.std(ddof=1), "mean_quoted_uncertainty": u.mean(),
                     "intervals_containing_1": float(np.mean(np.abs(x - 1) < 1.96 * u)),
                     **{v: verdicts.count(v) for v in ("supported", "inconclusive", "rejected")},
                     "gain_check_passed": sum(bool(r[i][3]) for r in rows)}
    save_result("interval_coverage", out)
    print(out)


if __name__ == "__main__":
    main()
