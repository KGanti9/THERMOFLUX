# Results so far

Section 1 checks the numerics. Sections 2 to 5 use **synthetic data**: temperatures from an exact
solution, with assumed inputs and artificial noise. None of it is evidence about a real stack.
Numbers come from `results/*.json`.

Assumed throughout: R = 3e-4 m²K/W per contact, loss 2.5 W/m²K, fast sensors 1.0 s, slow sensors
4.3 s, noise 0.05 K, one reading per second for 20 minutes.

## 1. Is the solver solving its equations correctly?

![Convergence](../figures/fig1_convergence.png)

*Figure 1. Largest error from 0.5 to 120 s after contact. Left: against the exact solution of the
full planned stack, with contact resistance, side loss and sensor lag. Right: time-step error
alone, on a fixed mesh.*

| Check | Result |
|---|---|
| Order in space, full planned stack | 1.98 to 2.01 |
| Order in time, TR-BDF2 | 2.0 at T2; 2.0 to 2.3 at T1 |
| Error at the chosen mesh and 0.1 s step | 1.5 mK at T1, 0.4 mK at T2 |
| Built-in error estimate for the same run | 1.5 mK and 0.4 mK |
| Energy imbalance over 20 minutes | 7 parts in 10¹¹ of the heat moved |
| Bugs planted on purpose | 11 of 11 caught by the physics and exact-solution tests |

The energy balance closes by construction, so it catches coding mistakes, not inaccuracy. The
planted-bug check earned its place: at first one test compared a sensor-position error with
itself and missed it. That test was fixed.

![Ringing](../figures/fig2_ringing.png)

*Figure 2. Why Crank-Nicolson was not used. The cell beside a near-perfect contact, 0.5 s step.*

![Error history](../figures/fig3_error_history.png)

*Figure 3. Error over time at the chosen settings.*

## 2. Does the fit recover a known answer?

![Lag corrections](../figures/fig4_lag_corrections.png)

*Figure 4. Error in fitted R, no noise. Orange: lag ignored. Blue: three corrections.*

- With matched sensors, R is recovered to 0.04% or better without noise. With noise, repeats
  scatter by 0.4 to 0.6%, as the quoted standard error says.
- Ignoring a 3.3 s lag difference shifts R by about 39% on bare aluminium, 15% through 6.35 mm
  steel and 12% through 12.7 mm steel. The independent review's separate model gave 38.6%, 14.8%
  and 11.9%.
- **Fitting the lag along with R is the weakest correction on bare aluminium**, leaving a 6.4%
  error. The two sensors differ by one lag divided by another, not by a single lag, and the fit
  hides the mismatch in R. With a perfectly fast T1 the error falls below 0.1%.
- Its quoted standard error, 1.2%, gives no hint of this.

## 3. What can one run determine?

![Sensitivity](../figures/fig5_sensitivity.png)

*Figure 5. Change in T2 when one input changes.*

![Profile](../figures/fig6_profile.png)

*Figure 6. Best fit possible with R held at a wrong value.*

- R and the loss coefficient separate easily, because they act at different times.
- **R and steel conductivity cannot be separated by one run** (correlation above 0.99). If both
  are free, R can be 40% wrong while the fit worsens by only 3 mK, far below the noise.
- Fitting both steel thicknesses together cuts the noise-only error in R from 25% to 0.9% with
  steel conductivity free. It assumes the same R in both builds, which real reassembly may break.
- On bare aluminium, R and the aluminium's heat capacity are inseparable for the same reason.
  Weighing and measuring the blocks matters more than better sensors.

## 4. How uncertain would a fitted R be?

![Error budget](../figures/fig7_error_budget.png)

*Figure 7. Contribution of each source to the uncertainty in R, one run.*

- Total standard uncertainty is about 8% on bare aluminium, 9% with 6.35 mm steel and 13% with
  12.7 mm steel. Noise contributes about 0.5%.
- Aluminium heat capacity dominates (about 8%), then the steel properties.
- For 6.35 mm steel the budget gives 9.3%. One hundred random repeats, each refitted, gave 9.4%.
- Predicting the 12.7 mm run from a 6.35 mm fit, with 20% rebuild scatter in R, gives a 95% band of
  up to ±0.48 K. Many wrong models would fit inside it, so matching that temperature curve is weak
  evidence.

## 5. Can the planned lag test tell right from wrong?

![Lag prediction](../figures/fig8_lag_prediction.png)

*Figure 8. Virtual campaigns: lag measured on two bare runs, prediction for 12.7 mm steel, three
steel runs. Pass band 0.75 to 1.25, set before any data.*

| What the slow sensors really do | Campaigns | Measured ÷ predicted | Supported | Inconclusive | Rejected |
|---|---:|---:|---:|---:|---:|
| First-order lag, as assumed | 40 | 1.01 | 100% | 0 | 0 |
| Half the signal arrives early | 16 | 1.18 | 19% | 81% | 0 |
| Probes read 2% low (heat lost along the stem) | 16 | 1.31 | 0 | 69% | 31% |
| Lag 40% shorter in the second stack | 16 | 0.60 | 0 | 25% | 75% |
| Probes read 1% low | 16 | 1.13 | 69% | 31% | 0 |
| Probes read 1% high | 16 | 0.89 | 63% | 38% | 0 |

What this means for the experiment:

1. **Compare the change in R in m²K/W, not as a percentage of R.** The absolute change hardly
   depends on R, because it is close to d / C_below. The percentage does depend on R, so 20%
   rebuild scatter enters it. The standard uncertainty of the test ratio is 6% with the absolute
   change and 15% with a percentage frozen in advance. At 15%, the 95% interval is wider than the
   pass band, so the test could never pass. (Dividing by the R fitted in the same run also avoids
   the problem.)
2. **The test responds to the mean lag, not to the shape of the response.** A sensor whose
   response is not first order can still pass. Passing would show that one mean lag carries over
   between stacks. It would not show that the lag is first order.
3. **Compare the misfit of the lag measurement with the noise.** It was 0.07 K for a true
   first-order lag, which is just the noise of two sensors, 0.09 K for the two-path sensor and
   0.16 K for the 2% low probe.
4. **A small gain error can pass for lag.** A slow probe reading 2% low shifts the ratio by 30%.
   Compare the slow and fast probes of each block in the assembled stack at the end of a run, not
   only in a bath. At the 1% limit set for that comparison, the ratio still moves by 11 to 13%.
   No campaign was wrongly rejected, but about a third (11 of 32) became inconclusive. The 1%
   limit therefore protects against a false rejection, not against a wasted experiment. The shift
   is roughly proportional to the gain error, so 0.5% would cost about 6%. A limit that tight
   needs better matched probes than assumed here: with 0.3% uncertainty in each probe, the
   difference between two good ones is already 0.4%.
5. **"R against fit start time" does not reveal an ignored lag in this layout.** In the example file
   R moved by less than 1% for starts from 3 to 20 s, although it was 15% too high. Correlation between
   neighbouring residuals did reveal it: +0.35, against +0.01 with matched sensors.

The one-line ratio predicts 36%, 13% and 10% for the three stacks, against 38%, 15% and 12% from the
full model. Its rival, which divides by the whole delay, gives 29%, 7% and 4%. The ratio is
therefore 6 to 16% low by itself, and uses part of the 25% allowance before any measurement error.

**Is the quoted interval honest?** The virtual campaigns above take their interval from the scatter
of many campaigns, which a real experiment cannot do. So the code meant for recorded runs, which
works out its own interval from one campaign, was run on 24 more
(`results/interval_coverage.json`, right answer 1):

| Stack | Mean ratio | Actual scatter | Quoted uncertainty | Intervals containing 1 | Good probes failing the 1% check |
|---|---:|---:|---:|---:|---:|
| 6.35 mm steel | 1.02 | 0.030 | 0.058 | 24 of 24 | 1 of 24 |
| 12.7 mm steel, held out | 1.01 | 0.048 | 0.076 | 24 of 24 | 3 of 24 |

The quoted uncertainty is larger than the scatter, so the interval is cautious. A likely reason,
not tested, is that it adds the lag, depth and gain errors as if they were independent, although the
same sensors are used in both stacks. The cost is that some verdicts will be inconclusive when a
sharper interval would decide. It was left as it is, because errors that these data do not contain
(tilt, heat flowing around the layer) will use some of the margin.

This run also exposed a fault in the procedure. In 1 of the 24 campaigns a 0.3% probe error hid the
whole heat loss, the fitted loss went to zero, and the code refused to save a prediction. R was
within 2.5% in that fit, so the code now records a zero loss and goes on.

## Limits

- The synthetic sensors are guesses at how real ones might misbehave.
- The campaigns are few (16 for each faulty case), so the percentages are rough: 75% is 12 of 16.
- They leave out errors in material properties, tilt, two-dimensional flow and foam heat storage.
- In the first table, the interval behind each verdict is the scatter of the 40 campaigns in which
  the assumptions hold. The second table uses the interval the real analysis would quote.
