# Stage B · Dataset and ML research evidence

## B-001 · Ingestion and coverage

**Status:** Complete
**Branch:** `research/b-001-ingestion-coverage`
**Tracking:** [Stage B issue #2](https://github.com/tfatharvaa/boxbox/issues/2)
**Review:** [PR #5](https://github.com/tfatharvaa/boxbox/pull/5), open; GitHub Actions run 3 passed all Python and frontend jobs on Linux, macOS and Windows.

### Scope and source

Ingest Formula 1 race results and lap records from 2019 through the latest completed season. The official 2026 calendar ended with Abu Dhabi on December 6. The current scope ends at 2026. [2026 Abu Dhabi Grand Prix](https://www.formula1.com/en/racing/2026/united-arab-emirates)

Used the publicly available Jolpica delayed CSV database dump, uploaded December 7, 2026. The archive hash is `fbfba0e79619613313ae5f40ed3c9972a03fa1f375d57c26a2193fd17e525be9`. Local source archive and partitions are under ignored `data/raw/`; neither is tracked by Git. Jolpica documents the dump and free delayed access in its [database dump guide](https://github.com/jolpica/jolpica-f1/blob/main/docs/database_dumps.md).

### Existing local inventory

The legacy local data contains interim lap checkpoint snapshots for laps 5, 10, 15, 20 and 25. Each file has years 2019–2023 and 103–104 distinct race records. The lap 10 weather snapshot also has 104 races. A separate `lap10_base_missing.csv` contains seven 2023 races that are not represented in the primary lap 10 base file. These are checkpoint tables, not complete lap-by-lap source records, and do not cover seasons after 2023.

| Snapshot | Rows | Race records | Year coverage |
| --- | ---: | ---: | --- |
| lap 5 base | 1,996 | 103 | 2019–2023 |
| lap 10 base | 2,067 | 104 | 2019–2023 |
| lap 10 weather | 2,075 | 104 | 2019–2023 |
| lap 15 base | 1,955 | 103 | 2019–2023 |
| lap 20 base | 1,935 | 103 | 2019–2023 |
| lap 25 base | 1,918 | 103 | 2019–2023 |

### Acceptance evidence to collect

- One event inventory with expected and loaded race counts by season.
- Full results coverage for each included event, with driver identity and classification status retained.
- Lap tables checked for event/driver/lap key uniqueness, valid lap chronology, and missing or exceptional records.
- A documented exclusion and exception list, including event-level failures and partial driver/lap coverage.
- Reproducible ingestion command and source/cache provenance. Raw timing data and caches remain local and ignored by Git.

### Completed coverage audit

The import command is `python scripts/data/import_jolpica_dump.py --dump-path data/raw/jolpica-f1-delayed.csv.zip --start-year 2019 --end-year 2026`.

| Season | Completed races | Result driver rows | Lap rows |
| --- | ---: | ---: | ---: |
| 2019 | 21 | 420 | 23,625 |
| 2020 | 17 | 340 | 18,400 |
| 2021 | 22 | 440 | 23,688 |
| 2022 | 22 | 440 | 23,529 |
| 2023 | 22 | 440 | 24,386 |
| 2024 | 24 | 479 | 26,574 |
| 2025 | 24 | 479 | 26,657 |
| 2026 | 23 | 506 | 26,817 |
| **Total** | **175** | **3,544** | **193,676** |

The dump contains 176 2019–2026 race calendar entries: 175 completed races and one cancelled 2026 Saudi Arabian Grand Prix. Formula 1 confirmed that Bahrain and Saudi Arabia would not take place in April, and later confirmed Sepang would host the Bahrain Grand Prix. These schedule exceptions are retained in the manifest. [Cancellation notice](https://www.formula1.com/en/latest/article/bahrain-and-saudi-arabian-grands-prix-will-not-take-place-in-april.1hnqllVG85RSt8pbFc5Ivx), [Malaysia host confirmation](https://www.formula1.com/en/latest/article/formula-1-and-fia-confirm-malaysia-will-join-2026-calendar-as-host-venue-for-bahrain-grand-prix.6lL7vjFEM2VVynRHvg1TCf)

All completed events start at lap 1. The driver-level audit found no internal missing lap numbers between each driver's first and last recorded lap. It records 86 result entries with no lap rows, which includes drivers without race timing records, and six disagreements between source `laps_completed` and ingested lap row counts. Eleven races have a highest recorded lap below the originally scheduled distance. These remain visible in `driver_coverage.csv` and `coverage_manifest.csv` for explicit review.

The source dump provides race results, driver identity, lap time, lap position, and fastest-lap flags. It does not provide sectors, tyre compounds, stint age, pit in/out times, or race-control history. Those remain explicit data limitations for later source supplementation and B-002 feature construction.

## B-002 · Versioned Parquet and cutoff-safe snapshots

**Status:** Complete
**Branch:** `research/b-002-parquet-cutoff-snapshots`
**Tracking:** [Stage B issue #6](https://github.com/tfatharvaa/boxbox/issues/6)
**Dependency:** B-001 [PR #5](https://github.com/tfatharvaa/boxbox/pull/5)

`scripts/data/build_analytical_dataset.py` derives an immutable dataset version from source partition hashes and transformation/schema revisions, writes results, laps, and lap-cutoff snapshots to Parquet, and exposes DuckDB views. Snapshots use lap observations through cutoffs 5, 10, 15, 20, and 25; final winner is kept as a separate label.

The local build produced version `race-parquet-v1-17deb502df59f2af`: 175 events, 3,544 result rows, 193,676 lap rows, and 17,290 snapshots. Rebuilding into a separate version directory produced the same version and identical SHA-256 hashes for all three Parquet files. DuckDB returned 2019–2026 result counts matching the B-001 coverage totals. The full local Python suite passed (23 tests); the focused snapshot suite checks that later laps and final outcomes cannot change cutoff features, and an end-to-end fixture rebuild checks reproducible hashes and DuckDB queries. GitHub Actions run 6 passed all Python and frontend jobs on Linux, macOS, and Windows. [PR #7](https://github.com/tfatharvaa/boxbox/pull/7) is open, stacked on [B-001 PR #5](https://github.com/tfatharvaa/boxbox/pull/5).

Rebuild command: `python scripts/data/build_analytical_dataset.py --raw-root data/raw/race_sessions --versions-root data/versions --cutoffs 5 10 15 20 25`. The real dataset and DuckDB file remain under ignored `data/`. The B-001 source omits sectors, tyres, pits, and race-control; B-003 supplements tyre stints.

## B-003 · Initial race-progress models

**Status:** Complete
**Branch:** `research/b-003-initial-models`
**Tracking:** [Stage B issue #8](https://github.com/tfatharvaa/boxbox/issues/8)
**Review:** [PR #9](https://github.com/tfatharvaa/boxbox/pull/9) is open, stacked on B-002 PR #7; CI for the tyre-source supplement is pending.

Command: `python scripts/models/train_stage_b_models.py --dataset-dir data/versions/race-parquet-v1-17deb502df59f2af --output-dir data/experiments/b003 --cutoffs 5 10 15 20 25`.

The script trains scaled logistic models for winner and podium probability and Ridge regressors for finish position and next-lap pace. It keeps feature columns to B-002 snapshots and joins result/lap targets separately. Winner predictions are normalized within each event and cutoff. The main chronological split is train 2019–2023, validation 2024, untouched test 2025–2026. Fixed seed is 42; models, metrics and provenance are written under ignored `data/experiments/b003/`.

On the 47 eligible test races at each cutoff, winner top-1 accuracy is 55.3–61.7%, exactly matching the current-leader heuristic at every cutoff. Podium average precision is 0.715–0.771 and ROC AUC is 0.940–0.951. Expected-finish MAE is 2.67–3.06 places, worse than current position (2.61–2.87). Next-lap pace MAE is 3.45–24.55 seconds, worse than carrying forward the last observed lap time (2.25–4.18 seconds); lap 15 includes a large error. These simple models do not beat their baselines, and winner probabilities are not calibrated. No main race model is adopted.

OpenF1 publishes historical stint data from 2023 onward, including compound, stint lap bounds, and tyre age at stint start ([OpenF1 API documentation](https://openf1.org/docs/#stints)). I retrieved the 93 completed race sessions for 2023–2026. The local raw source files stay under ignored `data/raw/openf1_stints/`; `scripts/data/ingest_openf1_stints.py` can fetch the same yearly records when the endpoint is reachable, and `scripts/data/build_openf1_tyre_dataset.py` joins them to B-002 lap rows.

The supplemental dataset is `openf1-tyre-v1-e8147be3c2df36bc`: 5,422 source stint records, 5,330 valid stints matched to drivers, and 104,433 lap rows annotated with compound and tyre age. It records 49 stints without a driver match, 43 invalid stint intervals/age records, and one ambiguous event/driver lap where two intervals overlap; the two overlapping rows are excluded. A slope is estimated for 4,486 stints with at least five interior lap times after excluding the first and last lap.

The direct tyre-age experiment trains on 2023–2024, validates on 2025, and tests on 2026. It predicts each stint’s descriptive OLS lap-time slope from compound, starting tyre age, start lap, and driver. In validation, MAE was 0.812 seconds per tyre-age lap versus 0.687 for a compound-median baseline. On the untouched 2026 test, MAE was 0.699 versus 0.578 and R² was -0.016. Do not adopt it: fuel burn and race-lap trend move with tyre age, and track evolution, traffic, weather, and car condition remain uncontrolled. This is an exploratory within-stint slope model, not a causal tyre degradation estimate.

The older lap 5/10/15/20/25 interim snapshots also support a separate checkpoint pace-change proxy. It uses 2019–2021 for training, 2022 for validation, and 2023 for test. Test MAE versus a zero-change baseline is 2.45 vs 2.39 seconds at lap 5, 3.16 vs 4.13 at lap 10, 5.00 vs 8.55 at lap 15, and 1.72 vs 4.78 at lap 20. It remains exploratory and is not called tyre degradation.

All initial B-003 objectives now have baseline evidence; no model is adopted. B-004 adds cutoff-bounded per-driver features and compares logistic regression, histogram gradient boosting, random forest, XGBoost classification, and an XGBoost pairwise ranker under fixed chronological splits. Engineered base features cover position gain, gap trend, pace slope and recent pace change, sector variability, tyre compound/age, stint, and pit history. The 2024 validation comparison now includes observed weather and UTC-verified race-control ablations, with 315 records across five cutoffs and seven feature groups; each cutoff has 24 eligible winner-labeled races. The report includes top-1/top-3, log loss, multiclass Brier, 10-bin calibration diagnostics, per-model runtime, race-level metrics, and paired 2,000-draw race-cluster bootstrap intervals.

Historical clock checks matched TracingInsights `session_start_time` to F1Archive lap-one starts exactly across 38 races; FastF1 lap-end times aligned to F1Archive within 0.2 seconds across 44 races. OpenF1 2023–2024 lap starts were checked against independent F1Archive times; one event (2023 Belgium) exceeded the 1-second event threshold and was withheld, along with 98 individual cutoff rows whose clock residual exceeded 1 second or had no verified match. Only observed weather is used; modeled ERA5 is kept out. FastF1 2021–2022 race-control timestamps have unknown timezone origins and remain excluded.

Base models fit 2019–2022, Platt calibration fits 2023, and validation scores 2024. Before opening 2025–2026, the saved B-003 logistic baseline was replayed on 2024 and the B-004 strategy logistic model with 2023 Platt calibration was selected for one final comparison. On 47 paired test races across five cutoffs, candidate-minus-incumbent mean log loss was -0.129 (95% CI -0.217 to -0.036), multiclass Brier -0.057 (-0.106 to -0.008), and top-1 +0.017 (-0.017 to +0.055). Per-season results differ: 2025 proper-score intervals favor the candidate; 2026 intervals include zero and candidate ECE is higher. Weather/race-control ablations remain unadopted. No model is activated or published. LightGBM and CatBoost remain unavailable locally. The fixed final comparison and validation candidate-selection evidence are in [B-004 candidate report](../research/B004_CANDIDATE_COMPARISON.md) and [temporal ablation record](../research/B004_TEMPORAL_ABLATIONS.md); [PR #13](https://github.com/tfatharvaa/boxbox/pull/13) and [issue #12](https://github.com/tfatharvaa/boxbox/issues/12) remain open.


B-005 exports the selected B-004 logistic candidate with per-cutoff 2023 Platt calibrators into ignored local artifacts. Re-loaded bundles matched in-memory raw logits and calibrated probabilities exactly on 256 validation rows per cutoff. The five bundles total 12,938 bytes; fit/calibration took 0.029 seconds, race-field inference p50/p95 was 0.392/0.420 ms, and process RSS was 236 MB on the local Apple Silicon machine. A model-card draft remains local. No candidate is activated or released; operator approval remains required. See [B-005 export and parity evidence](../research/B005_CANDIDATE_EXPORT.md).
