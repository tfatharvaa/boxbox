# Progress

**Active stage** [Stage B · Dataset and ML research](docs/stages/B_ML_RESEARCH.md)

| Task | Status | Evidence or remaining work |
| --- | --- | --- |
| 0-001 | Complete | Source, artifacts, frontend working changes, and staging set audited. [Baseline report](docs/progress/BASELINE.md). |
| 0-002 | Complete | Root Git baseline tagged `v1.0.0` at `ac6a95d`. Frontend history kept at `archive/frontend-original` and all current frontend source included in the tag. |
| 0-003 | Complete | FastAPI, production Next.js, browser prediction paths, and legacy Streamlit verified on Apple Silicon. |
| 0-004 | Complete | Recorded checkpoint dataset checks, one reproducible training run repeated twice, inference latency and sampled memory. Known defects and the archived-metrics discrepancy are documented. |
| 0-005 | Complete | Public repository `tfatharvaa/boxbox` is connected through the sanitized publish copy. Stage tracking issues A–D are on the public [BoxBox Roadmap project](https://github.com/users/tfatharvaa/projects/1). `main` requires pull requests and resolved conversations, with force pushes and deletion disabled. GitHub Actions run 1 passed; GitHub has not exposed any status check contexts in the branch rule picker yet. Planning files and `F1_Code.zip` remain outside the public repo. The working repository remains local without a remote to keep planning files out of GitHub. |

| Task | Status | Evidence or remaining work |
| --- | --- | --- |
| A-001 | Complete | Python 3.14 and Node 24 verified on Apple Silicon. GitHub Actions is configured for macOS, Windows and Linux. GitHub Actions run 1 passed. |
| A-002 | Complete | Eight regression checks cover prediction and API behavior, including checkpoint selection and serving feature isolation. Existing checkpoint scores are independent binary estimates. [Stage A evidence](docs/progress/STAGE_A.md). |
| A-003 | Complete | Validated and cached model loading. Warm ensemble latency improved from 115.3 ms to 68.6 ms in the paired benchmark. |
| A-004 | Complete | Both prediction routes distinguish unavailable races from missing or incompatible artifacts. Existing success responses are preserved. |
| A-005 | Complete | Python regression checks, compilation, frontend lint and production build passed locally. GitHub Actions run 1 passed. |

| Task | Status | Evidence or remaining work |
| --- | --- | --- |
| B-001 | Complete | Imported the Jolpica delayed race database dump into local event partitions for 2019–2026. Coverage includes 175 completed races, one official cancellation, 3,544 classified result entries and 193,676 lap records. The audit found no internal lap-number gaps, with 86 result entries having no lap rows and six source-reported lap-count disagreements retained for review. [PR #5](https://github.com/tfatharvaa/boxbox/pull/5) is open; CI run 3 passed on Linux, macOS and Windows. [Stage B evidence](docs/progress/STAGE_B.md). |
| B-002 | Complete | Built and independently reproduced Parquet version `race-parquet-v1-17deb502df59f2af` from B-001 with matching file hashes, DuckDB views, and cutoff-safe snapshots. All 23 local tests and all six cross-platform CI jobs passed. [PR #7](https://github.com/tfatharvaa/boxbox/pull/7) is open, stacked on B-001, and tracked by [issue #6](https://github.com/tfatharvaa/boxbox/issues/6). |
| B-003 | Complete | Initial cutoff models cover winner, podium, finish position, next-lap pace, and an OpenF1-informed within-stint tyre-age slope. Validation and test show no candidate beats its simple baseline; no model is adopted. All data/artifacts stay local. The expanded [PR #9](https://github.com/tfatharvaa/boxbox/pull/9) is open and tracked by [issue #8](https://github.com/tfatharvaa/boxbox/issues/8). |

The Stage B branch is `research/b-001-ingestion-coverage`. Research records should capture experiment ID, question, data revision, split, feature schema, seed, command, metrics, cost and adoption decision.
