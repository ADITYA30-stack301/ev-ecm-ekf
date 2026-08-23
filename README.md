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


## 8. Next Steps

- Implement a basic (linear) Kalman Filter using this state-space model
- Extend to an Extended Kalman Filter (EKF) to handle the OCV-SoC 
  non-linearity in the measurement equation
- Validate against a second, independent dynamic profile (e.g., FUDS) not 
  used in parameter identification.
