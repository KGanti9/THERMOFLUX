# Method

Written so that each step can be explained at a whiteboard. Code is in `src/thermoflux/`.

## 1. Equations

Take a thin slice of one layer, thickness dx and area A. Heat stored per second equals heat
conducted in, minus heat conducted out, minus heat lost through the sides:

    rho cp dT/dt = d/dx( k dT/dx ) - (h_side P / A) (T - T_ambient)

P is the perimeter. The loss term is there because the stack sits in foam, not in a perfect
insulator.

**At a contact** the same heat leaves one layer as enters the next, but the temperature jumps,
because real surfaces touch at only a few points:

    q = (T_above - T_below) / R          R = 1 / h_c, in m2 K/W

**At the ends** the face temperature, the flux, or an exchange coefficient h is given.

**A sensor** is taken to respond as a first-order lag: `tau dTm/dt + Tm = T_local`. This is an
assumption the experiment has to test.

## 2. Space: finite volumes

Each layer is cut into equal cells, and the energy balance above is written for each cell.

Why this and not finite differences or finite elements:

- **Heat is conserved exactly.** What leaves one cell enters the next, by construction.
- **A contact is just a resistor.** Between two cell centres the resistances add: half a
  cell, the contact, half a cell. `link = 1 / (half_above + R + half_below)`. No special
  equation is needed, and R = 0 is an ordinary case.
- Finite elements earn their complexity on awkward shapes. This problem is a line.

The result is a set of ordinary equations, one per cell: `C dT/dt = -K T + g(t)`. C is the
heat capacity of each cell, K holds the conductances and is symmetric, and g is heat from
outside.

The error falls as the square of the cell size.

## 3. Time: TR-BDF2

An explicit step would have to be shorter than about dx²/(2 alpha), or 5 ms for the aluminium
cells used here. An implicit step has no such limit, so three implicit methods were compared:

| Method | Error falls as | On the sudden contact at t = 0 |
|---|---|---|
| Backward Euler | step | Smooth, but 50 to 75 times less accurate at a 0.5 s step |
| Crank-Nicolson | step² | Accurate, but can ring for many steps (figure 2) |
| **TR-BDF2** | step² | Accurate and does not ring |

Crank-Nicolson rings because it multiplies the fastest-decaying patterns by nearly -1 each
step, so they flip sign instead of dying. TR-BDF2 multiplies them by nearly 0. This property is
called L-stability. It matters here twice: contact is a shock, and a recorded T1 is noisy.

One step has two halves. A trapezoidal step goes to t + 0.586 dt. A second-order backward
formula, using the start and that midpoint, then goes to t + dt. The odd fraction, 2 - √2,
makes both halves use the same matrix, so it is factorised once per run. The matrix is
tridiagonal and positive definite, so each solve costs a few operations per cell.

*Limit:* TR-BDF2 can overshoot by up to about 2.5% beside a sudden change if the step is long.
The solver warns if any temperature leaves its physical bounds by more than 1%.

Sources: Bank et al. (1985), IEEE Trans. CAD 4(4), which introduced the method;
[Hosea and Shampine (1996)](https://pages.mtu.edu/~struther/Courses/OLD/Other/LessOld/5628_11/TRBDF2_Hosea_AppNumMath_20_pp21-37_1996.pdf),
Appl. Numer. Math. 20, 21-37;
[Østerby (2003)](https://tidsskrift.dk/daimipb/article/view/7115) on Crank-Nicolson
oscillations. These were located for this document but not read in full. The behaviour
claimed above is what `scripts/verify.py` shows.

## 4. The driven model

The recorded T1 replaces everything above its sensor. The source block's temperature, its
contact with block 1 and the moment of placement then drop out.

**Why a shared lag cancels.** The stack is linear and starts uniform, so T2 is T1 passed
through a fixed response. A lag is also a fixed response, and the order of two such responses
does not matter: lag then stack equals stack then lag. If both sensors have the same lag, the
relation between their readings is unchanged. If the stack does not start uniform this fails,
and a test shows it failing.

**Known property of the cut.** The model starts exactly at the sensor plane, not at the
nearest cell. Half a cell of error there (0.4 mm) would shift R by about 1%.

## 5. Fitting

R and the loss coefficient h are adjusted to minimise the squared difference between predicted
and recorded T2. They are fitted as logarithms, which keeps them positive. The standard error
from a fit covers **random noise only**, assuming it is independent.

If the lag is fitted too, it is applied to the prediction and never to the recording. An
earlier version filtered the recording. With noise present, that rewarded a false lag, because
smoothing noise shrinks the residual, and R came out about 40% high on bare aluminium. A
synthetic study exposed it, and a test now guards against it.

## 6. What can be determined

The sensitivity matrix J holds the change in each reading per unit change in each input. If
two columns have the same shape, those inputs cannot be told apart. The tools report the
standard error with everything else known, the standard error when fitted together, the
correlation and the condition number. A profile, which refits everything else at fixed values
of R, shows the same thing without assuming linearity.

## 7. Uncertainty

An error e in an input held fixed moves the fitted values by `-(JᵀJ)⁻¹ Jᵀ j e`, where j is the
sensitivity to that input. Independent sources add in quadrature. Four things are kept apart:

| Kind | Where it is handled |
|---|---|
| Numerical error | `estimate_numerical_error`: repeat with half the cell size and step |
| Measurement noise | Standard error of the fit |
| Uncertain inputs (properties, positions, offsets) | `uncertainty.budget`, checked by Monte Carlo |
| Model-form error (is heat flow 1-D? is the lag first order?) | **Not covered by any number here.** Only the experiment can show it |

## 8. The main test

1. On bare aluminium, compare the slow sensor with the fast one beside it: lag difference d.
2. For steel, compute the change in fitted R that ignoring d would cause. Freeze it.
3. Fit the steel runs with a fast-fast and a fast-slow pair. Compare the change with step 2.

`lag_test.py` enforces the order. The freeze step reads d from at most two bare runs, takes R from
T1 and T2 of the 6.35 mm steel runs, and saves the predicted change for both steel stacks. It does
not convert T3 or T5 of a steel run to numbers and does not open any 12.7 mm file. The saved file
holds a fingerprint (SHA-256) of every file used and is never overwritten. The compare step stops
if the prediction is missing or if any of those files has changed. This prevents accidents. It
cannot stop someone deleting the prediction and starting again, so commit the file to version
control, where the date is visible, before running the compare step.

**Gain check.** At the end of a run each block is nearly uniform, so the two sensors in it should
agree. The code averages the last 5 minutes and reports, for each block, the slow sensor minus the
fast one as a fraction of the rise above room temperature. The limit is 1%, set before any data.

**The one-line version.** In an insulated stack the mean delay between two planes is the sum of
(resistance × heat capacity below it) along the way. A contact adds R C_below. A sensor lag adds
d. A fit that knows nothing of d explains it with extra resistance:

    change in R ≈ d / (sum of C_below over the contacts)

The delay formula was checked against the exact transfer function to 1 part in 10,000. The step
from delay to fitted R is approximate, because a least-squares fit does not match mean delays
exactly.

## 9. Assumptions

| Assumption | What it leaves out | When it fails | Effect |
|---|---|---|---|
| Heat flows in one dimension | Edge effects, heat passing around the layer through foam | Poorly conducting layers | Biases R; not estimated here |
| Constant properties | Change with temperature | Wide temperature range | Expected small over 20 to 43 °C, not quantified |
| Uniform layers | Alloy and thickness variation | Mixed stock | Enters through property uncertainty |
| One constant loss coefficient | Heat stored in the foam | First minutes | Distorts h most, R less |
| R constant during a run, equal at both contacts | Settling, tilt, different finishes | Mass lifted at placement | Only the average is found |
| Uniform start | Heat left from the last run | Short waits | Breaks the lag cancellation |
| First-order sensor lag | Real probe behaviour, heat drawn along the leads | Embedded sheathed probes | See results.md, section 5 |
| Sensor does not disturb the block | Hole and paste | Large holes in thin blocks | Not quantified |
| No heat source inside | None expected | A heater in the stack | None in this design |
