"""Write the synthetic files in examples/. SYNTHETIC: stand-ins for real runs."""
import numpy as np
from common import NOISE, R_TRUE, ROOT, STACKS, clean_recording

from thermoflux import load_run
from thermoflux.lag_prediction import with_contact_resistance
from thermoflux.synthetic import with_noise

rng = np.random.default_rng(2026)
one = clean_recording(load_run(STACKS["steel_6mm"][1]))
with_noise(one, NOISE, rng).save(ROOT / "examples" / "synthetic_steel_6mm.csv")

folder = ROOT / "examples" / "campaign"
folder.mkdir(exist_ok=True)
plan = [("bare", "bare", 2), ("calibration", "steel_6mm", 2), ("held_out", "steel_13mm", 3)]
text = ["# SYNTHETIC campaign for trying scripts/run_lag_test.py. Copy the layout for real runs.",
        "offsets_K = { T1 = 0.0, T2 = 0.0, T3 = 0.0, T5 = 0.0 }  # from the bath or null test",
        "sensor_depth_uncertainty_m = 0.0005  # standard uncertainty, assumed",
        "sensor_gain_uncertainty = 0.003      # standard uncertainty, assumed"]
for role, stack, count in plan:
    text += ["", f"[{role}]", f'case = "../../simulations/planned_{stack}.toml"', "runs = ["]
    for i in range(count):
        R = R_TRUE * np.exp(rng.normal(0, 0.2))  # every rebuild gives another R
        run = with_contact_resistance(load_run(STACKS[stack][1]), "T1", R)
        name = f"synthetic_{stack}_{i + 1}.csv"
        with_noise(clean_recording(run), NOISE, rng).save(folder / name)
        text.append(f'  {{ file = "{name}", contact_at_s = 0.0 }},')
    text.append("]")
(folder / "campaign.toml").write_text("\n".join(text) + "\n")
