# Changelog

## Unreleased

- Added the v2 roadmap, stage gates, engineering specifications, contribution workflow, and Stage 0 inventory.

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
