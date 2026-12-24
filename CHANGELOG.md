# Changelog

## Unreleased

- Added TracingInsights/FastF1 race timing, tyre, weather, race-control and status records for all 38 races in 2019–2020, plus F1Archive interval feeds for every race from 2019–2022. The versioned lap-state table now covers all seasons with supported sectors and tyres; the temporal table has 4.2 million timestamped intervals and observed weather, race-control and status records across 2019–2026. ERA5 remains a separate modeled weather supplement. Raw source files remain local and ignored.
- Added F1Archive race-lap tables for 175/175 races as local, ignored source inputs with per-file hashes. The v6 lap-state build now populates sectors, compound and tyre age on more rows and direct lap-level status on 193,415/193,676 rows. Existing OpenF1, FastF1 and TracingInsights values remain higher priority; remaining source nulls and unmatched keys are documented.
- Completed the per-season and per-race B-006 field audit for sectors, tyres, lap status, and pit data. Confirmed timestamped track-status events cannot recover a whole-lap status value; the 261 missing direct lap statuses and all remaining sector gaps stay explicit.
- Added B-004 cutoff-safe lap-state feature snapshots and a validation-only comparison across logistic regression, histogram gradient boosting, random forest, and XGBoost with three feature ablations. Validation uses 2024 only; no model is selected. Weather/race-control alignment, calibration, and race-cluster uncertainty remain open.
- Added top-3 and 10-bin calibration diagnostics plus deterministic 2,000-draw race-cluster bootstrap intervals to the B-004 validation report. Merged completed PRs #5, #7, #9, and #11 into `main`; task issues #6, #8, and #10 closed automatically, and merged topic branches were deleted.
- Expanded B-004 feature engineering with position gain, gap/pace trends, sector variability, compound indicators, and strategy-history groups; added an XGBoost pairwise ranker and per-candidate runtimes.
- Added chronological Platt calibration: train base models on 2019–2022, fit calibrators on 2023, and evaluate on 2024. Calibration modestly improved Brier/ECE but worsened log loss; no adoption.
- Added verified lap-cutoff clock bridges for observed weather and race-control features, with per-event/per-lap rejection of misaligned timestamps. Expanded B-004 to seven feature groups and paired race-cluster ablation intervals; weather and race-control gains were mixed, so no temporal feature group is adopted. The validation evaluator continues to exclude test seasons.
- Selected the B-004 strategy logistic model with 2023 Platt calibration on paired 2024 validation evidence, then ran one locked comparison against the saved B-003 logistic baseline on 2025–2026. Combined paired race-cluster intervals favor the candidate on log loss and multiclass Brier; 2026 uncertainty and weaker calibration prevent model activation or publication.

- Added the v2 roadmap, stage gates, engineering specifications, contribution workflow, and Stage 0 inventory.

- Added a local B-005 candidate export workflow with per-cutoff bundles, serialization parity checks, resource measurements, and a model-card draft. Artifacts remain ignored and are not activated or released.

## v1.0.0

The original extracted university project includes race winner prediction, historical datasets and experiments, a FastAPI backend, a Next.js frontend, and a legacy Streamlit application. The tagged source and observed behavior are recorded in the [Stage 0 baseline](docs/progress/BASELINE.md).
- Stage A: corrected ensemble confidence attribution, validated model names, returned 404 for races without predictions, cached loaded models, added prediction API regression checks, and documented local setup with a CI workflow.

- Stage A: added artifact feature-count and prediction-interface validation, refreshed cached models when files change, restricted local CORS origins, and added clear service-unavailable handling.

- Stage 0: connected the sanitized public `boxbox` repository, created Stage A–D tracking issues, and verified the first GitHub Actions run passed.
- Stage 0: completed the public BoxBox Roadmap project with Stage A–D issues and protected `main` with pull request and conversation resolution requirements.
- Stage B: ingested 2019–2026 race results and lap timing records from the Jolpica delayed CSV dump, with a local coverage manifest and driver-level exceptions report.
- Stage B: fixed source-schema handling and lap-time precision; PR #5 CI passed on Linux, macOS and Windows.
- Stage B: added reproducible versioned Parquet results/laps/snapshots and DuckDB views; B-002 cutoff-safe snapshot and rebuild checks passed.
- Stage B: added initial cutoff-aware winner, podium, finish-position, next-lap pace, and OpenF1-informed within-stint tyre-age slope baselines. No model is adopted because none beats a simple baseline or supports a causal tyre-degradation claim.
