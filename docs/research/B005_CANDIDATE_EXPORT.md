# B-005 · Local candidate export and parity

**Experiment:** `B-005-local-candidate-export-v1`  
**Artifact version:** `b005-candidate-7e243acb4fbf4a4a`  
**Candidate:** B-004 strategy logistic regression with per-cutoff Platt calibration fit on 2023

## Export protocol

- Fit five cutoff-specific base models on 2019–2022, then fit each calibration layer on 2023.
- Use feature schema `b004-cutoff-features-v2`: position, gaps, pace/sectors, tyres, stint and pit history.
- Use 2024 rows only for deterministic serialization parity and inference-resource measurements. The export workflow filters model fitting to 2019–2023 and does not read 2025–2026 feature rows.
- Save one joblib bundle per cutoff with model, calibrator, feature list, split, seed and schema metadata. Binaries and manifests remain under ignored `data/experiments/b005/exports/`.

## Numerical parity and resources

For each cutoff, reloaded bundle predictions matched the in-memory model and calibrator on 256 deterministic 2024 validation rows. Maximum absolute difference was **0.0** for both raw logits and calibrated probabilities at every cutoff.

| Measure | Result |
| --- | ---: |
| Total fit and calibration time (five cutoffs) | 0.029 s |
| Total serialized artifact size | 12,938 bytes |
| Race-field inference latency, p50 | 0.392 ms |
| Race-field inference latency, p95 | 0.420 ms |
| Peak process RSS | 236,306,432 bytes |

Timing and RSS are a single local Apple Silicon observation, not a cross-machine service-level claim. The per-cutoff artifact SHA-256 values, row counts, package versions and measurements are in the local export manifest. The second parity/export pass yielded identical artifact hashes and exact prediction parity.

## Model card status and limitations

A model-card draft is generated beside the local artifacts. It records intended use, data split, feature schema, final comparison, limitations and resource measures. The candidate is **not** wired to product inference, activated, or released. B-004's one-time final comparison improved combined proper scores, but the 2026-only confidence intervals include zero and calibration error is worse than the incumbent. LightGBM and CatBoost were unavailable. Source-level data gaps and seasonal clock limits remain in [B-004 temporal evidence](B004_TEMPORAL_ABLATIONS.md) and [B-004 candidate results](B004_CANDIDATE_COMPARISON.md).

## Reproduction

```sh
.venv/bin/python scripts/models/export_b005_candidate.py
```

The output is ignored local research material. It is not a releasable model bundle.
