# THERMOFLUX-X

How far does a slow temperature sensor distort a contact resistance measured from
transient temperatures, and can that error be predicted in advance for a different stack?

This repository holds the computational half of the project: a verified one-dimensional
heat-conduction solver for layered stacks, and the analysis that will be applied to the
experiment.

> **No measurement has been made yet.** Every result here is either a check of the
> numerics or a study on synthetic data. Contact resistance, heat loss, sensor lags and
> noise are assumed values. See [STATUS.md](STATUS.md).

## The physical problem

A warm aluminium block (43 °C at most) is placed on a stack of blocks and a test layer that
starts at room temperature. Heat crosses the contacts between the layers, and sensors in the
blocks record it. The temperature measured in the upper block drives the model, which
predicts the lower one. The contact resistance is adjusted until they agree. A sensor that
responds slowly looks like extra resistance, and that is the error being studied.

## Install and run

Python 3.11 or newer.

```
git clone https://github.com/KGanti9/THERMOFLUX.git
cd THERMOFLUX
python -m venv .venv
source .venv/bin/activate                                          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m pytest                                                   # 1 to 2 min
python -m thermoflux simulations/planned_steel_6mm.toml --out run.csv
python scripts/fit_recording.py simulations/planned_steel_6mm.toml examples/synthetic_steel_6mm.csv
```

The main test runs in two steps, so that the answer cannot influence the prediction:

```
python scripts/run_lag_test.py freeze examples/campaign/campaign.toml prediction.json    # 10 s
python scripts/run_lag_test.py compare examples/campaign/campaign.toml prediction.json   # 25 s
```

`freeze` reads the bare-aluminium runs and only T1 and T2 of the 6.35 mm steel runs. `compare` opens
the rest, and refuses to run without the saved prediction. The example campaign is synthetic.

| To reproduce | Run | Time on 4 cores |
|---|---|---|
| Figures 1 to 3, `results/verification.json` | `python scripts/verify.py` | 10 s |
| Figure 4, `results/estimation.json` | `python scripts/study_estimation.py` | 1 min |
| Figures 5 and 6, `results/identifiability.json` | `python scripts/study_identifiability.py` | 10 s |
| Figure 7, `results/uncertainty.json` | `python scripts/study_uncertainty.py` | 40 s |
| Figure 8, `results/lag_prediction.json` | `python scripts/study_lag_prediction.py` | 5 min |
| `results/interval_coverage.json` | `python scripts/study_interval_coverage.py` | 4 min |
| Check that the tests notice planted bugs | `python scripts/check_tests_catch_bugs.py` | 15 s |

Set `OPENBLAS_NUM_THREADS=1` before the studies; they already use one process per core.

## Where things are

| Path | Contents |
|---|---|
| `src/thermoflux/solver.py` | The solver. Start here |
| `src/thermoflux/stack.py`, `boundary.py`, `materials.py`, `sensors.py` | Geometry and mesh, end conditions, properties, sensor lag |
| `src/thermoflux/reference.py` | Exact solutions, written independently of the solver |
| `src/thermoflux/driven_model.py`, `estimation.py` | The model used for fitting, and the fit |
| `src/thermoflux/identifiability.py`, `uncertainty.py`, `lag_prediction.py` | What the data can determine, how wrong it could be, and the main test |
| `src/thermoflux/lag_test.py` | The freeze and compare steps for recorded runs |
| `src/thermoflux/synthetic.py`, `recording.py` | Labelled synthetic data; reading recorded runs |
| `materials/materials.toml` | Published properties, each with its source |
| `simulations/*.toml` | The planned stacks. Assumed values are marked |
| `documentation/method.md` | Equations, numerical method and why it was chosen, assumptions |
| `documentation/results.md` | Verification and synthetic-study results, with limits |

## Licence

MIT. See [LICENSE](LICENSE).
