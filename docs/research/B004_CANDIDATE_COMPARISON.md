# B-004 · Candidate selection and final comparison

**Experiment:** `B-004-final-candidate-test-v1`  
**Candidate:** B-004 logistic regression with strategy features and Platt calibration fit on 2023  
**Incumbent:** saved B-003 logistic winner models, fit on 2019–2023

## Candidate selection on 2024 validation

The saved B-003 models were replayed on the same 2024 event/cutoff observations as B-004. Their reproduced aggregate validation metrics matched the recorded B-003 metrics. Select one candidate for a single final comparison: the B-004 logistic model with position, gap, pace, tyre and pit features, calibrated on the separate 2023 season.

Across 24 races and five cutoffs (120 paired event/cutoff scores), candidate-minus-incumbent paired race-cluster differences were:

| Metric | Mean difference | 95% race-cluster CI |
| --- | ---: | ---: |
| Log loss | -0.1803 | [-0.3095, -0.0396] |
| Multiclass Brier | -0.0936 | [-0.1627, -0.0208] |
| Top-1 accuracy | +0.0167 | [-0.0167, +0.0500] |

Mean 10-bin ECE was 0.1444 for the candidate and 0.1937 for B-003. The proper-score intervals favor the candidate; top-1's interval spans zero. This evidence justified a final comparison, not promotion.

## Locked final comparison protocol

- Candidate base models fit on 2019–2022; each Platt calibrator fit on 2023.
- Incumbent is the saved B-003 logistic model for the corresponding cutoff, fit through 2023.
- Score 2025 and 2026 once at cutoffs 5, 10, 15, 20, and 25. No tuning or changes based on test results.
- Report each season and the combined result for log loss, multiclass Brier, top-1/top-3 and 10-bin ECE. Paired intervals resample race clusters (10,000 draws, seed 42); only paired event/cutoff fields with one winner in both arms are included.
- Outputs stay under ignored `data/experiments/b004/`.

## Final comparison results

The comparison covered 24 races in 2025 and 23 in 2026 (47 combined), with five cutoffs per race. Candidate-minus-incumbent paired differences:

| Set | Paired races | Log-loss delta (95% CI) | Brier delta (95% CI) | Top-1 delta (95% CI) | Top-3 delta (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025 | 24 | -0.2150 [-0.3158, -0.1090] | -0.0941 [-0.1624, -0.0248] | +0.0083 [-0.0250, +0.0417] | +0.0167 [0.0000, +0.0417] |
| 2026 | 23 | -0.0384 [-0.1805, +0.1067] | -0.0176 [-0.0881, +0.0501] | +0.0261 [-0.0348, +0.0870] | -0.0087 [-0.0609, +0.0522] |
| Combined | 47 | -0.1286 [-0.2169, -0.0363] | -0.0567 [-0.1055, -0.0077] | +0.0170 [-0.0170, +0.0553] | +0.0043 [-0.0255, +0.0340] |

Combined mean metrics were:

| Metric | B-004 candidate | B-003 incumbent |
| --- | ---: | ---: |
| Log loss | 1.1111 | 1.2397 |
| Multiclass Brier | 0.5579 | 0.6145 |
| Top-1 accuracy | 0.6043 | 0.5872 |
| Top-3 accuracy | 0.9362 | 0.9319 |
| 10-bin ECE | 0.1432 | 0.1444 |

2025's paired proper-score intervals favor the candidate. The 2026 intervals include zero for every paired metric, and 2026 ECE is 0.2481 for the candidate versus 0.0455 for the incumbent. Aggregate proper scores improve, but the season split shows material uncertainty and inconsistent calibration. Do not activate or publish this model. Treat these test results as final for this candidate; any further model selection needs fresh future races or a new pre-registered protocol.

## Reproduction

```sh
.venv/bin/python scripts/models/evaluate_b004_candidate_test.py
```

The command writes `data/experiments/b004/candidate-test.json`, which is local and ignored. B-004 temporal feature ablations and clock alignment evidence are in [B004_TEMPORAL_ABLATIONS.md](B004_TEMPORAL_ABLATIONS.md).
