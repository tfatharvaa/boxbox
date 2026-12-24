# B-004 · Temporal feature clock validation and ablations

**Experiment:** `B-004-model-family-validation-v5-temporal`  
**Clock build:** `B-004-temporal-clock-alignment-v1`  
**Question:** Can observed weather and race-control feeds be joined to a driver's completed-lap prediction cutoff without assuming the scheduled session start is the live-timing clock origin, and do those features improve winner forecasts?

## Data and clock checks

- Lap-state input: `race-lap-state-v6-35a8f63cef1f8b03`; temporal input: `race-temporal-data-v7-81100449e538b460`.
- For 2019–2020, TracingInsights `session_start_time` matches F1Archive lap-one `start_ns` exactly across 38 races.
- For 2021–2022, FastF1 lap-end `Time_s` aligns with F1Archive `end_ns` within 0.2 seconds across 44 races. These validated feed offsets allow observed session-elapsed weather to map to the F1Archive stream clock.
- For 2023–2024, OpenF1 lap `date_start + lap_duration` is the cutoff clock. OpenF1 documents `date_start` as approximate; lap starts were cross-checked against independent F1Archive lap nanoseconds. The 2023 Belgian Grand Prix (round 13) had a 2.16-second event p95 residual and was withheld. Individual lap/cutoff rows with residual above 1 second or without an aligned F1Archive match were also withheld: 98 cutoff rows total.
- Weather rows are restricted to observed session feeds. ERA5 modeled weather is excluded. Race-control rows are restricted to verified UTC timestamps; FastF1 2021–2022 race-control timestamps have unknown timezone origin and are excluded. The evaluator reads only 2019–2024; 2025–2026 stay closed.

The 2024 validation set still has 24 winner-labeled races at each of five cutoffs. The extended validation feature file has 12,500 driver/cutoff rows through 2024. Source tables and experiment outputs remain local under ignored `data/`.

## Evaluation protocol

- Base model fit: 2019–2022; Platt calibration fit: 2023; validation: 2024.
- Cutoffs: laps 5, 10, 15, 20, and 25. Seed 42; fixed model configurations; no validation tuning.
- Models: logistic regression, histogram gradient boosting, random forest, XGBoost classifier, and XGBoost pairwise ranker. LightGBM and CatBoost were unavailable locally.
- Feature groups: position; position plus gaps; position, gaps, and pace; strategy including tyres/pits; then weather, race-control, and both temporal groups added to strategy.
- Metrics: top-1/top-3, log loss, multiclass Brier, 10-bin ECE, 2,000-draw race bootstrap intervals, and paired race-cluster bootstrap differences across cutoffs.

## Results

Across uncalibrated classifier records, the strategy group averaged top-1 0.642, top-3 0.873, log loss 1.293, multiclass Brier 0.569, and ECE 0.222. The leader baseline averaged top-1 0.633.

Paired race-cluster mean changes versus the strategy group, averaged over models and cutoffs, were:

| Added features | Log-loss change | Brier change | Top-1 change |
| --- | ---: | ---: | ---: |
| Weather | +0.001 | -0.0005 | -0.005 |
| Race control | +0.009 | -0.0003 | 0.000 |
| Weather and race control | +0.026 | +0.0009 | -0.010 |

Positive loss/Brier changes are worse. Effects vary by model. Weather did not produce a consistent paired log-loss improvement; race control helped some models and harmed others; using both together increased average log loss and lowered top-1. No candidate or temporal feature group is selected.

Platt calibration is mixed across model/feature groups; it is not applied universally. The logistic strategy candidate below is calibrated because its validation log loss, Brier, and ECE improved against the fixed B-003 logistic baseline.

## Candidate decision and final comparison protocol

The B-003 saved logistic winner models were replayed on the same 2024 events and cutoffs as B-004 to obtain paired race-level scores. Recreated B-003 validation metrics match its recorded report. Among the B-004 strategy models, select **logistic regression with Platt calibration fit on 2023** as the single candidate for the one-time final comparison. It had the strongest combined validation log loss, Brier, and calibration among the evaluated strategy configurations. Against B-003 logistic on 120 paired event/cutoff records (24 events, five cutoffs), its paired race-cluster deltas were:

| Metric (candidate minus B-003) | Mean delta | Paired race bootstrap 95% CI |
| --- | ---: | ---: |
| Log loss | -0.1803 | [-0.3095, -0.0396] |
| Multiclass Brier | -0.0936 | [-0.1627, -0.0208] |
| Top-1 accuracy | +0.0167 | [-0.0167, +0.0500] |

Mean 10-bin ECE was 0.1444 for the candidate and 0.1937 for B-003. Top-1's interval spans zero, so the validation does not establish an accuracy gain. The paired improvements in both proper scores and lower ECE justify a final comparison; they do not establish production readiness.

Before opening the test comparison, lock it to this one candidate and the saved B-003 logistic incumbent. Fit the candidate base models on 2019–2022, fit Platt calibrators on 2023, and score 2025–2026 once. Do not tune or select cutoffs, features, models, or calibrators using those results. Report each season and the combined test set at the five fixed cutoffs using log loss and multiclass Brier as primary metrics, top-1/top-3 and 10-bin ECE as supporting metrics, and paired race-cluster bootstrap intervals (10,000 draws, seed 42). Compare only races and cutoffs with valid winner labels in both arms. No activation or publication follows from this research comparison.

## Reproduction

```sh
.venv/bin/python scripts/models/build_b004_features.py
.venv/bin/python scripts/models/build_b004_temporal_features.py
.venv/bin/python scripts/models/evaluate_b004_models.py
.venv/bin/python -m pytest -q
.venv/bin/python -m compileall -q scripts/models/build_b004_temporal_features.py scripts/models/evaluate_b004_models.py tests/test_b004_features.py
```

The OpenF1 lap timestamp semantics are documented in the [official API reference](https://openf1.org/docs/#laps). Its approximate timestamp caveat is handled by the cross-source clock checks and explicit exclusions above.

**Decision:** Temporal groups were not adopted. The strategy logistic model with 2023 Platt calibration was selected from the 2024 validation comparison and received the one-time 2025–2026 comparison documented in [B004_CANDIDATE_COMPARISON.md](B004_CANDIDATE_COMPARISON.md). Aggregate proper scores improved against B-003, but 2026 results and calibration remain uncertain. Do not activate or publish a model.
