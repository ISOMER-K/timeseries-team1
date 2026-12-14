# Time Series Analysis Project Ideas

## Overview

This document summarizes three candidate project directions for the Time Series Analysis course.

The three options are evaluated with the following criteria:

- Clear identity as a **time-series analysis project**, not just generic ML on sequential data
- A meaningful temporal phenomenon such as trend, lag, regime change, autocorrelation, residual dynamics, or trajectory evolution
- Defensible novelty relative to the original dataset/task
- Feasibility within roughly **two months**
- Reasonable balance between research value and execution risk

---

# Option 1. BMS: Change-Point-Aware Battery Degradation Forecasting

## 1. Core idea

Use Battery Management System (BMS) time-series data to model how battery capacity degrades over repeated charge/discharge cycles.

Instead of directly predicting Remaining Useful Life (RUL) from static features, model the **degradation trajectory itself** and investigate whether the battery transitions through different degradation regimes during its lifetime.

### Main research question

> **Does battery degradation follow one stable trend, or are there identifiable change points where degradation dynamics accelerate or otherwise change?**

Secondary question:

> **Can explicitly modeling degradation regime changes improve future capacity forecasting and RUL estimation?**

---

## 2. Why this is a time-series problem

Battery degradation naturally contains:

- short-term cycle-to-cycle variation
- long-term downward trend
- possible nonlinear degradation rate
- possible structural breaks / change points
- exogenous effects such as temperature, voltage, current, and charge/discharge conditions

Instead of treating every cycle independently,

\[
X_t \rightarrow RUL_t
\]

the project models

\[
Capacity_{1:t} \rightarrow Capacity_{t+1:t+h}
\]

and derives RUL from the predicted future trajectory.

---

## 3. Candidate target variables

Primary targets:

- Battery capacity
- State of Health (SOH)

For example,

\[
SOH_t = \frac{Capacity_t}{InitialCapacity}
\]

RUL can then be estimated as the future cycle at which SOH crosses an end-of-life threshold, for example

\[
SOH_t < 0.8
\]

---

## 4. Proposed analysis pipeline

### Step 1. Exploratory time-series analysis

For each battery cell:

- visualize capacity over cycle number
- identify long-term degradation trend
- inspect local fluctuations
- compare degradation trajectories across cells
- analyze temperature/current/voltage effects
- inspect ACF/PACF of detrended or differenced signals where appropriate
- test whether a single global degradation trend is plausible

### Step 2. Baseline forecasting models

Possible baselines:

- naive trend extrapolation
- linear degradation model
- exponential degradation model
- Holt trend model
- ARIMA / ARIMAX
- regression using cycle number and operating conditions

### Step 3. Change-point detection

Detect cycles where degradation dynamics change.

Candidate methods:

- PELT
- Binary Segmentation
- Bayesian change-point detection
- piecewise linear regression
- switching/state-space models

Conceptually,

\[
C_t =
\begin{cases}
f_1(t), & t < \tau_1 \\
f_2(t), & \tau_1 \le t < \tau_2 \\
f_3(t), & t \ge \tau_2
\end{cases}
\]

where \(\tau_i\) are detected change points.

### Step 4. Regime-aware forecasting

Compare:

1. global model using the full history
2. recent-window model
3. change-point-aware model focused on the current degradation regime

Possible forecasting models:

- piecewise linear model
- ARIMA / ARIMAX
- state-space model
- gradient boosting
- lightweight GRU as an extension

### Step 5. RUL estimation

Forecast future capacity and estimate when the predicted trajectory first crosses the EOL threshold.

Compare RUL estimation errors across models.

---

## 5. Main novelty

Do **not** frame the novelty as:

> "We use a new ML model for RUL prediction."

That research space is already crowded.

A stronger framing is:

> **We explicitly model temporal regime changes in battery degradation and test whether those regime transitions improve long-horizon capacity and RUL forecasting.**

The project is therefore about the **temporal structure of degradation**, not merely model comparison.

---

## 6. Possible research questions

### RQ1
Do battery degradation trajectories contain statistically meaningful change points?

### RQ2
Are the detected change points consistent across battery cells?

### RQ3
Do operating conditions help explain when batteries enter faster degradation regimes?

### RQ4
Does change-point-aware forecasting improve long-horizon capacity prediction?

### RQ5
Does the improvement translate into better RUL estimation?

---

## 7. Expected strengths

- Very strong fit for time-series analysis
- Clear long-term trend
- Forecasting target is well defined
- Classical and modern methods can both be used
- Easy to interpret
- Low data-engineering burden
- Negative results are still meaningful

---

## 8. Main risks

The main uncertainty is the exact structure of the in-house BMS dataset.

Important checks:

- number of battery cells
- number of cycles per cell
- availability of full-lifetime degradation trajectories
- degree of variation across cells
- synchronized temperature/current/voltage variables
- whether meaningful degradation regime shifts actually exist

If there are only a few cells or very smooth trajectories, the change-point analysis may be weak.

---

## 9. Minimum viable fallback

If change-point analysis is not sufficiently meaningful:

> **Forecast future SOH using classical time-series models and ML models with exogenous operating variables.**

This makes BMS relatively low risk.

---

# Option 2. R-ECO: Weather-Regime-Aware PV Forecast Error Modeling

## 1. Core idea

Use photovoltaic (PV) generation data and weather variables to study the **temporal structure of forecast errors**.

Instead of only asking:

> "Which model predicts PV output best?"

ask:

> **Are PV forecast errors themselves temporally predictable, and does their predictability depend on weather conditions?**

---

## 2. Core hypothesis

Suppose a baseline model predicts

\[
\hat{y}_t
\]

while the true PV output is

\[
y_t
\]

Define the forecast residual:

\[
e_t = y_t - \hat{y}_t
\]

If the forecast error is purely unpredictable, \(e_t\) should behave approximately like white noise.

However, if:

- residual autocorrelation exists
- residual variance changes by weather condition
- consecutive errors cluster
- systematic bias appears in unstable weather

then the error process itself contains useful time-series structure.

---

## 3. Main research question

> **Are PV forecast errors temporally structured rather than random, and do different weather regimes produce different error dynamics?**

Secondary question:

> **Can weather-regime-aware residual modeling improve the final PV forecast?**

---

## 4. Why this is a time-series project

PV generation contains:

- strong intraday seasonality
- longer-term seasonal variation
- irradiance dependence
- temperature effects
- temporal autocorrelation
- weather-driven regime changes

Forecast residuals may additionally contain:

- autocorrelation
- persistent bias
- heteroskedasticity
- regime-dependent structure

This allows analysis of both the original series and the residual series.

---

## 5. Proposed analysis pipeline

### Step 1. Explore the original PV series

Analyze:

- daily generation profile
- seasonal variation
- irradiance relationship
- temperature relationship
- decomposition
- ACF/PACF
- stationarity after appropriate adjustment
- cross-correlation with weather variables

### Step 2. Build baseline forecasts

Possible baselines:

- naive persistence
- seasonal naive
- exponential smoothing
- SARIMA
- SARIMAX
- LightGBM / XGBoost

The objective is not leaderboard optimization, but the generation of meaningful forecast residuals.

### Step 3. Residual diagnostics

For each model,

\[
e_t = y_t - \hat{y}_t
\]

Analyze:

- ACF/PACF
- Ljung-Box test
- residual distribution
- bias by time of day
- variance by weather condition
- error clustering during rapidly changing weather

### Step 4. Define weather regimes

Potential regimes:

- clear
- partly cloudy
- cloudy
- stable high irradiance
- rapidly changing irradiance
- abrupt weather transitions

Regimes can be defined by:

- physically motivated thresholds
- clustering
- irradiance variability
- available weather variables

### Step 5. Compare residual dynamics across regimes

Test whether:

\[
P(e_t \mid Regime=A)
\]

differs from

\[
P(e_t \mid Regime=B)
\]

Questions:

- Is residual autocorrelation stronger under unstable weather?
- Does bias systematically change across regimes?
- Is residual variance larger in specific regimes?
- Are errors more persistent under certain meteorological conditions?

### Step 6. Residual correction

Build a second-stage error model:

\[
\hat{e}_t =
f(e_{t-1}, e_{t-2}, \dots, Weather_t, Regime_t)
\]

Then correct the baseline forecast:

\[
\hat{y}_t^{corrected}
=
\hat{y}_t + \hat{e}_t
\]

Compare:

1. baseline forecast
2. global residual correction
3. weather-regime-aware residual correction

---

## 6. Main novelty

Do not frame the contribution as:

> "We forecast PV generation using model X."

PV forecasting is already heavily studied.

A stronger framing is:

> **We investigate when PV forecast residuals cease to behave like white noise, how residual predictability changes across weather regimes, and whether this structure can be exploited for forecast correction.**

The focus becomes **temporal failure-mode analysis**.

---

## 7. Possible research questions

### RQ1
Do baseline PV forecast residuals contain significant autocorrelation?

### RQ2
Does residual autocorrelation change across weather regimes?

### RQ3
Which conditions produce the strongest persistent forecast bias?

### RQ4
Can residuals be predicted from previous residuals and exogenous weather variables?

### RQ5
Does regime-aware correction outperform a single global correction model?

---

## 8. Evaluation

Forecast metrics:

- MAE
- RMSE
- MAPE / sMAPE
- normalized error

Residual diagnostics:

- Ljung-Box statistics
- ACF magnitude
- mean bias
- variance
- regime-wise error

Important comparison:

> overall forecasting performance vs performance specifically under difficult weather conditions

---

## 9. Expected strengths

- Excellent fit with course material
- Natural use of SARIMA/SARIMAX
- Natural use of exogenous variables
- Strong residual-analysis component
- Interpretable weather regimes
- Existing research provides good baselines
- Low data-engineering risk
- Negative findings are still meaningful

---

## 10. Main risks

- R-ECO already includes forecast error correction
- novelty must be distinguished from the original work
- weather-regime definitions must not be arbitrary
- other teams may use the same dataset

The strongest differentiation is:

> **temporal residual dynamics + regime-dependent predictability**

rather than generic reforecasting.

---

## 11. Minimum viable fallback

Even if regime-aware correction does not improve prediction:

> **Analyze whether forecast residuals are temporally predictable under different weather conditions.**

This still produces a meaningful time-series study.

---

# Option 3. Baseball Pitching Mechanics: Pose Time Series to Pitch Location / Zone

## 1. Core idea

Use MLB pitching videos from the Picklebot dataset.

Extract pitcher body keypoints from each video using a pretrained pose estimator such as ViTPose.

Convert each pitch into a multivariate pose time series and analyze whether variations in pitching mechanics predict where the pitch eventually arrives.

The primary target should preferably be **pitch location or pitch zone**, not simply ball/strike.

### Main research question

> **Can within-pitcher variations in pitching mechanics predict pitch location, and at what stage of the pitching motion does location become predictable?**

---

## 2. Data source

Candidate source:

- Picklebot-130K
- optionally metadata from Picklebot-2M

Picklebot-130K contains roughly 130,000 MLB pitch clips with metadata such as:

- pitcher
- pitch type
- velocity
- spin rate
- pitch zone
- count
- inning
- pitch result
- video information

The videos are already clipped and downsampled, so the project does not need to collect raw broadcasts from scratch.

---

## 3. Recommended scope

Do **not** process all 130K videos initially.

Recommended subset:

- 3–5 pitchers
- right-handed pitchers only for the first version
- one main pitch type per pitcher, ideally four-seam fastball
- pitchers with many repeated samples
- approximately 3,000–10,000 total pitches

Key design:

\[
\boxed{same\ pitcher + same\ pitch\ type}
\]

This reduces:

- pitcher-identity shortcuts
- pitch-type confounding
- handedness complexity
- camera variability
- total preprocessing cost

---

## 4. Why this is a time-series project

Each pitch is modeled as a temporal trajectory:

\[
X = \{X_1, X_2, \dots, X_T\}
\]

where each time step contains body pose features.

Example:

\[
X_t =
[
x_{shoulder,t},
y_{shoulder,t},
x_{elbow,t},
y_{elbow,t},
\dots
]
\]

Derived temporal features can include:

- joint velocity
- joint acceleration
- elbow angle
- knee angle
- torso lean
- wrist speed
- relative joint distances

The time axis itself becomes central because the project asks **when predictive information emerges during the motion**.

---

## 5. Keypoint extraction pipeline

### Step 1. Select pitchers and pitch types

Choose combinations with enough repeated pitches.

### Step 2. Extract frames

Convert each pitch clip to a frame sequence.

### Step 3. Run pose estimation

Possible pretrained estimators:

- ViTPose-B
- ViTPose-L
- RTMPose

No pose-model training is required initially.

An RTX 5070 Ti 16GB should be sufficient for offline inference on a controlled subset.

### Step 4. Pose quality control

Remove clips/frames with:

- severe occlusion
- low-confidence keypoints
- abnormal camera cuts
- missing pitcher
- incomplete motion

Manual cleaning must be minimized.

---

## 6. Spatial normalization

Raw image coordinates are not directly comparable.

Define pelvis center:

\[
c_t =
\frac{LHip_t + RHip_t}{2}
\]

Root-center each joint:

\[
p'_{j,t} = p_{j,t} - c_t
\]

Normalize scale using shoulder width or torso length:

\[
\tilde{p}_{j,t}
=
\frac{p_{j,t}-c_t}{s_t}
\]

This reduces effects from:

- image translation
- zoom
- crop size

Using only right-handed pitchers initially avoids left/right reflection problems.

---

## 7. Temporal alignment

This is likely the largest engineering challenge.

Different clips may contain different amounts of pre-pitch footage.

A practical alignment strategy:

1. detect the active pitching segment
2. estimate a release-related point using wrist/arm motion
3. crop a fixed window before release
4. resample each sequence to a fixed length

For example:

\[
X \in \mathbb{R}^{N \times 50 \times J \times 2}
\]

where:

- \(N\): number of pitches
- 50: normalized temporal length
- \(J\): number of joints
- 2: x/y

A consistent approximate alignment is sufficient for the MVP; a biomechanics-grade release detector is not necessary.

---

## 8. Prediction target

### Preferred MVP: pitch zone

Possible target formulations:

- coarse strike-zone region
- left / center / right
- high / middle / low
- inside / outside

### Optional extension: continuous pitch location

If reliable Statcast data can be joined:

\[
Pose_{1:T}
\rightarrow
(plate_x, plate_z)
\]

This would be the strongest physical target, but should be treated as an extension because the data join increases engineering burden.

---

## 9. Why ball/strike should not be the primary target

Called ball/strike depends on:

- umpire decisions
- catcher framing
- batter strike-zone height
- count context
- intentional chase pitches

Therefore:

\[
Pose \rightarrow CalledStrike
\]

contains substantial label noise unrelated to pitcher mechanics.

Pitch zone/location is more directly tied to the pitching motion.

---

## 10. Baseline and sequence models

Core model:

\[
X_{1:T} \rightarrow Y
\]

where \(Y\) is pitch zone/location.

### Baselines

Handcrafted temporal features +:

- logistic regression
- random forest
- XGBoost

Possible handcrafted features:

- final normalized joint positions
- average joint velocity
- maximum wrist velocity
- elbow-angle statistics
- temporal slopes

### Sequence models

- GRU
- LSTM
- TCN
- lightweight Transformer

The objective is **not** simply to show that a Transformer performs best.

The important question is how predictive information evolves over time.

---

## 11. Novelty 1: within-pitcher mechanics deviation

For pitcher \(i\), estimate the typical trajectory:

\[
\bar{X}_i(t)
\]

For pitch \(p\):

\[
D_{i,p}(t)
=
X_{i,p}(t)-\bar{X}_i(t)
\]

Then model:

\[
D_{i,p}(1:T)
\rightarrow
PitchLocation
\]

Main question:

> **When the same pitcher throws the same pitch type, do small deviations from their usual mechanics explain variation in final pitch location?**

This is stronger than pooling all pitchers and allowing the model to exploit identity.

---

## 12. Novelty 2: predictability emergence

Progressively reveal the motion:

\[
X_{1:0.2T} \rightarrow Y
\]

\[
X_{1:0.4T} \rightarrow Y
\]

\[
X_{1:0.6T} \rightarrow Y
\]

\[
X_{1:0.8T} \rightarrow Y
\]

\[
X_{1:T} \rightarrow Y
\]

Then plot prediction performance against the percentage of observed motion.

Main question:

> **At what stage of the pitching motion does pitch location become predictable?**

This makes the time axis itself part of the research contribution.

---

## 13. Novelty 3: phase importance

Approximate motion phases:

- setup / windup
- leg lift
- stride
- arm cocking
- acceleration
- release

Possible analyses:

- train on each phase separately
- mask one phase at a time
- compare feature importance
- compare truncated trajectories

Question:

> **Which phase of the pitching motion contains the strongest location-control signal?**

---

## 14. Possible research questions

### RQ1
Can pitch zone/location be predicted from pre-release pitching mechanics?

### RQ2
Does within-pitcher normalization improve prediction over pooled raw pose trajectories?

### RQ3
At what fraction of the pitching motion does location become meaningfully predictable?

### RQ4
Which joints or kinematic variables contribute most strongly?

### RQ5
Which motion phase contains the strongest predictive signal?

---

## 15. Expected strengths

- Very high originality for a course project
- Dataset construction itself is a contribution
- Strong visual presentation
- Clear sequential structure
- Good bridge between CV and time-series analysis
- Biomechanically interpretable
- Can produce more than just benchmark metrics

---

## 16. Main risks

### Pose extraction quality
Broadcast footage may contain:

- small pitcher scale
- blur
- occlusion
- camera variation

### Temporal alignment
Likely the largest engineering bottleneck.

### Target limitations
Picklebot-130K may only provide coarse pitch zones unless additional Statcast data are joined.

### Shortcut learning
If too many pitchers/pitch types are mixed, the model may learn:

- pitcher identity
- pitch type
- camera identity

instead of mechanics-to-location relationships.

### Manual cleaning
If too much clip-by-clip manual intervention is required, the project becomes impractical.

---

## 17. Go / No-Go pilot

Before fully committing, run a pilot on roughly 100–200 pitches.

The pilot should answer:

1. Does pose estimation reliably detect the pitcher?
2. Are keypoints stable across frames?
3. Can the pitching segment be extracted automatically?
4. Is temporal alignment reasonably consistent?
5. Are there enough repeated pitches for the same pitcher and pitch type?
6. Does the pitch-zone target have enough variation?

If these are mostly successful, scale to several thousand pitches.

If manual cleaning is heavy, switch early to BMS or R-ECO.

---

# Comparative Summary

| Criterion | BMS | R-ECO | Baseball Pose |
|---|---:|---:|---:|
| Time-series course fit | Excellent | Excellent | Good if framed around temporal dynamics |
| Data engineering burden | Low | Low | High |
| Novelty potential | High | High | Very high |
| Risk | Low–Medium | Low | High |
| Interpretability | High | High | High |
| ML/CV component | Medium | Medium | Very high |
| Unexpected data issues | Low | Low | High |
| Ease of proposal writing | High | High | Medium |
| Visual/demo impact | Medium | Medium | Very high |

---

# Recommended Positioning

## Option 1: BMS

**Recommended title**

> **Change-Point-Aware Forecasting of Battery Capacity Degradation and Remaining Useful Life**

Best when the team wants:

- strong time-series identity
- interpretable degradation analysis
- relatively low data-engineering burden
- moderate novelty with manageable risk

---

## Option 2: R-ECO

**Recommended title**

> **Weather-Regime-Aware Temporal Modeling of PV Forecast Errors**

Best when the team wants:

- safest execution
- strongest connection to classical time-series concepts
- residual diagnostics
- exogenous-variable modeling
- low engineering risk

---

## Option 3: Baseball Pose

**Recommended title**

> **Temporal Analysis of Pitching Mechanics for Pitch-Location Prediction**

Stronger research formulation:

> **How do within-pitcher deviations in pitching mechanics relate to pitch location, and at what stage of the pitching motion does location become predictable?**

Best when the team wants:

- highest originality
- CV + time-series integration
- strong visual results
- willingness to accept higher preprocessing risk

---

# Practical Decision Strategy

1. Request access to **BMS** and **R-ECO** immediately.
2. In parallel, run a **100–200 pitch Picklebot pilot**.
3. Evaluate:
   - pose quality
   - camera consistency
   - temporal alignment
   - sample counts
   - target usability
4. If the baseball preprocessing pipeline is sufficiently automatic, continue with it.
5. If substantial manual cleaning is required, switch to BMS or R-ECO before too much time is lost.

This gives the high-novelty baseball idea a fair test while preserving two lower-risk fallback options.
