# EV Battery Model-Based SoC Estimation (ECM + EKF)

Building a physics-based Equivalent Circuit Model (ECM) of a Li-ion cell 
from real dynamic test data, and a state-space model as the foundation for 
an Extended Kalman Filter (EKF) SoC estimator — a follow-up to two earlier 
projects (Coulomb counting and OCV characterization).

## 1. Motivation

Coulomb counting and OCV lookup (from earlier projects) each have 
limitations — Coulomb counting drifts without correction, and OCV alone 
only works at rest. A Kalman Filter fuses both, but requires an internal 
model of how the battery's terminal voltage responds to current — this is 
the Equivalent Circuit Model (ECM). This project builds that model from 
real pulse data and formalizes it into a state-space form, as the 
foundation for an EKF.

**Tech stack:** Python, pandas, numpy, scipy, matplotlib

**Pipeline:** ECM → Parameter identification → State-space model → 
Prediction → Measurement update → EKF → Validation

## 2. Dataset

CALCE Dynamic Stress Test (DST) data, INR 18650-20R cell (sample SP2), 
25°C, nominally starting from 50% SoC.

## 3. Equivalent Circuit Model

Used the standard 1RC Thevenin ECM: 
$$V_{terminal} = V_{OCV}(SoC) - I \times R_0 - V_1$$

where:

- $R_0$: instantaneous/ohmic resistance
- $R_1$: polarization resistance
- $C_1$: polarization capacitance
- $V_1$: voltage across the $R_1$-$C_1$ branch (time constant $\tau = R_1 \times C_1$)
- $V_{OCV}(SoC)$: open-circuit voltage obtained from the OCV-SoC characterization

## 4. Parameter Identification

### R0 (instantaneous resistance)

Extracted from the instantaneous voltage jump at three independent current 
step transitions in the DST profile, using `R0 = ΔV / ΔI`:

| Transition | R0 (Ω)  |
|------------|---------|
| 1          | 0.07046 |
| 2          | 0.07030 |
| 3          | 0.07027 |

**Mean R0 ≈ 0.0703 Ω**, consistent within ~0.3% across different current 
magnitudes and directions.

### R1, C1 (relaxation resistance and capacitance)

Fitting the relaxation time constant required a long, clean rest period — 
DST's active pulse cycles don't hold current at true zero for long enough 
for a reliable fit. A genuine ~170-second zero-current rest was located 
following a discharge pulse ending at t≈20875s, and used to fit:

using `scipy.optimize.curve_fit`, with initial guesses derived from the 
data itself...

$$V(t) = V_{\infty} - (V_{\infty} - V_0) \times e^{-t/\tau}$$

using `scipy.optimize.curve_fit`, with initial guesses derived from the 
data itself (first/last voltage values, τ estimated as roughly a third of 
the observation window) and physically-reasonable bounds.

**Fitted result:** V0 = 3.6517V, V_inf = 3.6681V, τ = 46.27s, **R² = 0.9942**

From this: `R1 = ΔV_relax / I = 0.0164 Ω`, and `C1 = τ / R1 ≈ 2821 F`.

**Note on C1's magnitude:** values in the hundreds-to-thousands of Farads 
are typical for battery ECM parameters — this represents electrochemical 
polarization/diffusion behavior, not a physical capacitor, and is 
consistent with published battery ECM literature.

## 5. State-Space Model

**State vector:** SoC and V1 (the RC branch voltage — not directly 
measurable).

**State transition (prediction) equations:**

$$SoC_{k+1} = SoC_k + \frac{\Delta t \times I_k}{3600 \times Q_{rated}} \times 100$$

$$V_{1,k+1} = V_{1,k} \times e^{-\Delta t/\tau} + I_k \times R_1 \times (1 - e^{-\Delta t/\tau})$$

**Measurement equation:**

$$V_{terminal,k} = V_{OCV}(SoC_k) - I_k \times R_0 - V_{1,k}$$

### Validation: zero-current sanity check

With current fixed at 0A, SoC stayed exactly flat and V1 correctly decayed 
to 0 — confirming the equations behave correctly in the trivial case.

### Validation: constant discharge current

With current fixed at -1.0A, SoC decreased linearly (matching Coulomb 
counting) and V1 smoothly approached its theoretical steady-state 
(I × R1 = -0.0164V), reaching ~97.6% of the way there after 170s — 
consistent with the ~3.7 time-constant window (theoretical: 97.5%).

### Validation: full model vs. real measured voltage

Simulated the complete state-space model (prediction + measurement) across 
a real discharge-to-rest transition and compared predicted vs. actual 
terminal voltage, starting from the documented SoC (50%).

**Result:** initial prediction error was ~0.17V, converging to under 3mV 
by the end of the 170-second window as the relaxation dynamics settled — 
This strong agreement in the relaxation trajectory demonstrates that
the identified R1/C1 branch captures the dominant first-order
transient behavior of this particular relaxation segment.
The initial offset and its correction over time is exactly the motivation 
for a Kalman Filter: correcting imperfect initial state assumptions using 
real-time measurement feedback, rather than relying on open-loop 
simulation alone.

![Measured vs Predicted Voltage](measured_vs_predicted_voltage.png)

The initial ~0.17V gap (driven by the imperfect assumed starting SoC) 
narrows rapidly, with the two curves becoming visually indistinguishable 
by roughly t=75-100s as the ECM's relaxation dynamics correctly capture 
the real voltage recovery shape.

## 6. Known Limitation: Cross-Sample OCV/ECM Inconsistency

Investigated whether a different starting SoC could better reconcile the 
model's voltage prediction with actual measurements. A brute-force search 
found that SoC=12.7% (not 50%) minimized error at the very first data 
point — but using this value as the starting point caused predictions to 
diverge badly (~0.17V error) for the remainder of the window, the opposite 
problem from before.

This was traced to a genuine dataset constraint, confirmed directly from 
CALCE's data documentation: **OCV characterization tests (Samples 1 and 3) 
and Dynamic Test Profile data (Sample 2) were performed on different 
physical cells** of the same model — there is no OCV data for the specific 
sample used in this DST test. Combining OCV data from one sample with ECM 
parameters from another introduces an unavoidable discrepancy: no single 
starting SoC can simultaneously satisfy both the OCV-based voltage level 
and the R1/C1-based relaxation trajectory.

**Decision:** the documented true starting SoC (50%) was used going 
forward, since it reflects the actual experimental protocol rather than a 
value reverse-fitted to a known-mismatched reference curve. This 
limitation would be resolved in a production setting by characterizing OCV 
and dynamic response on the same physical cell — a known constraint of 
combining public multi-sample datasets rather than a flaw in the modeling 
approach itself.


## 7. Extended Kalman Filter

### Measurement Jacobian

Since $V_{OCV}(SoC)$ is nonlinear, the EKF re-linearizes the measurement 
equation at every step, using the local slope of the OCV curve:

$$H = \begin{bmatrix} \dfrac{\partial V_{OCV}}{\partial SoC} & -1 \end{bmatrix}$$

computed numerically via finite differences:

$$\frac{\partial V_{OCV}}{\partial SoC} \approx \frac{V_{OCV}(SoC+\delta) - V_{OCV}(SoC-\delta)}{2\delta}$$

Testing confirmed the expected shape: 0.00399 at 50% SoC (flat middle) 
rising to 0.02170 at 5% SoC (steep edge) — directly reflecting the "voltage 
is a poor SoC indicator in the middle range" finding from Project 2. This 
Jacobian is what causes the filter to automatically trust voltage 
correction less near 50% SoC and more near the extremes, without that 
behavior being manually programmed in.

### State transition Jacobian and covariance propagation

$$F = \begin{bmatrix} 1 & 0 \\ 0 & e^{-\Delta t/\tau} \end{bmatrix}$$

$$P_{k+1|k} = F \times P_k \times F^T + Q$$

### Kalman gain and update

$$S = H \times P_{pred} \times H^T + R$$

$$K = \frac{P_{pred} \times H^T}{S}$$

$$\hat{x}_{k+1|k+1} = \hat{x}_{k+1|k} + K \times y_k, \quad y_k = V_{measured} - V_{predicted}$$

$$P_{k+1|k+1} = (I - K \times H) \times P_{pred}$$

### Initial single-window test

Run across the original 170-second zero-current rest window, the open-loop 
(Coulomb-counting-only) baseline stayed flat at 50%, as expected. The EKF, 
incorporating the (cross-sample-mismatched) OCV measurement, initially 
corrected sharply downward, then smoothly converged back toward 50% as 
successive measurements reinforced that no real SoC change was occurring — 
stable, well-behaved correction rather than oscillation or runaway drift.

## 8. Independent Validation (FUDS Profile)

Validated the EKF on CALCE's FUDS dataset — a genuinely independent dynamic 
profile not used for ECM parameter identification, same cell sample (SP2).

### Instability and diagnosis

The first run diverged catastrophically: SoC collapsed to 0% within ~400 
seconds and became permanently stuck there, eventually running to -51% 
before a physical bound was added. Diagnosed by inspecting the Kalman gain 
directly at the crash step: $K = 21.3$ — far too large, meaning a small 
0.098V innovation produced a >2 percentage-point SoC correction in a single 
step, compounding rapidly. Traced to $R_{noise}$ (assumed measurement 
noise) being set unrealistically small (0.0001) relative to the actual 
innovation magnitude, which reflects both real sensor noise and the known 
cross-sample OCV bias — not clean noise alone.

**Safety bound:** added SoC clipping to [0%, 100%], standard practice in 
production BMS systems, to prevent physically impossible state estimates.

### Systematic noise tuning

Empirically tuned $R_{noise}$ and $Q_{noise}$, checking stability and error 
at each step:

| Tuning stage | R_noise | Q_noise (SoC term) | MAE | RMSE |
|---|---|---|---|---|
| Initial (unstable) | 0.0001 | 0.01 | diverged to -51% | — |
| First stable | 1.45 | 0.01 | 7.76% | 8.94% |
| Reduced Q_noise | 1.45 | 0.0001 | 5.36% | 5.94% |
| Increased R_noise | 2.75 | 0.0001 | 5.36% | 5.94% |
| Final tuned values | 5.00 | 0.001 | 3.90% | 4.38% |

### Final result

![FUDS Validation](fuds_diagnostic.png)

At final tuned values, the EKF tracked Coulomb counting's overall 
depletion trend closely and smoothly, with no oscillation. It ran 
consistently slightly below the Coulomb counting baseline throughout most 
of the test — a stable, systematic offset consistent with the known 
cross-sample OCV bias, not filter instability. Both methods converged to 
nearly the same final value (Coulomb counting: -0.29%, EKF: 0.00%, clipped) 
despite diverging more substantially mid-test.

**Lesson:** Kalman/EKF noise parameters are not free to assume — they must 
reflect the actual quality and known biases of the reference signal being 
fused in. A mismatched or noisy reference requires deliberately higher 
measurement noise assumptions, or the filter overreacts to every 
discrepancy between model and measurement.

## 9. Limitations

- OCV and ECM parameters come from different physical cell samples (Section 
  6) — introduces a real, unavoidable inconsistency in the measurement 
  equation, and is the primary driver of remaining EKF error
- R1/C1 characterized at one SoC/temperature point (~50% SoC region, 25°C); 
  a more complete model would characterize these across multiple SoC levels
- Single-RC model used; a 2RC model would capture both fast and slow 
  relaxation dynamics more precisely, at the cost of added complexity
- Noise parameters ($R_{noise}$, $Q_{noise}$) were tuned empirically rather 
  than derived from rigorous sensor/model uncertainty analysis

## 10. Conclusions

Built and validated a complete ECM parameter identification, state-space 
model, and Extended Kalman Filter pipeline from real battery test data. R0 
was extracted with strong consistency (~0.3% spread across independent 
measurements); R1/C1 required a genuinely difficult search for a 
sufficiently long relaxation window, ultimately achieving an excellent fit 
(R² = 0.9942). A real, previously undiagnosed dataset limitation 
(cross-sample OCV/ECM mismatch) was investigated and confirmed directly 
from source documentation, rather than assumed away. The EKF's initial 
instability on independent validation data was properly diagnosed (via 
direct inspection of the Kalman gain) rather than patched blindly, and 
systematic noise tuning reduced error from divergence to a stable 3.90% MAE 
— with the remaining error honestly attributable to the documented 
cross-sample limitation rather than filter defects.

## 11. Next Steps

- Characterize OCV and dynamic response on the same physical cell sample to 
  eliminate the cross-sample mismatch
- Extend to a 2RC model for improved relaxation fidelity
- Derive $R_{noise}$/$Q_{noise}$ from rigorous sensor specifications and 
  model residual analysis, rather than empirical tuning alone
- Validate across multiple starting SoC levels and temperatures


