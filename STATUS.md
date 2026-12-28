# Project status: computation

Updated 27 December 2026.

| Item | State |
|---|---|
| Solver: layers, contacts, end conditions, side loss, sensor lag, driven mode | Done, verified |
| Material properties with sources | Three materials, published values only |
| Verification against exact solutions; mesh, step and energy checks | Done |
| Fitting, identifiability, uncertainty, lag-prediction test | Done on synthetic data |
| Reading and fitting recorded runs; prediction saved before withheld data are opened | Ready, tested on synthetic files only |
| Any real measurement | **None** |
| Comparison of model and experiment | **Not started; needs data** |
| Licence | MIT |
| Manuscript | Not started |

## Assumed, not known

Contact resistance 3e-4 m²K/W, loss 2.5 W/m²K, sensor lags 1.0 and 4.3 s, noise 0.05 K, rebuild
scatter 20%, and every uncertainty in `scripts/common.py`. Paper layers have no case file, because
the paper's resistance has not been measured.

## Known limits

- One dimension only. Heat bypassing the layer through the foam is not modelled.
- The foam's heat capacity is ignored.
- Predicted uncertainties do not include model-form error.
- One loss coefficient is shared by the sides and the bottom.

## Strict self-review of this milestone

Our own judgement, not an outside assessment.

| Category | Score | Why, and what would raise it |
|---|---:|---|
| Physical correctness | 7 | Standard equations, assumptions stated. 1-D flow and foam storage are unchecked |
| Numerical quality | 8 | Matches an exact solution of the full planned stack at second order; planted bugs are caught. No outside person has reviewed it |
| Software quality | 7 | Small, typed, tested, reproducible. Never used on a real recording |
| Uncertainty analysis | 6 | Budget agrees with Monte Carlo, but its inputs are judgements |
| Validation quality | 1 | Nothing has been compared with a measurement |
| Experimental quality | none | No experiment yet |
| Research contribution | 3 | Useful advice for the design, but no finding about the real world |
| Documentation | 7 | Reproducible from the README. |

**Highest priority:** real pilot data.
