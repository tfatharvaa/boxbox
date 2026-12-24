"""Export the selected B-004 research candidate locally and verify parity.

This workflow reads fit seasons 2019–2022, calibration season 2023, and
validation season 2024 only. It never reads test feature rows. Model binaries
and the generated model-card draft stay under ignored data/.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:  # Windows
    resource = None

import joblib
import numpy as np
import pandas as pd
import sklearn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.models.evaluate_b004_models import (  # noqa: E402
    ABLATIONS,
    fit_platt_calibrator,
    make_models,
    raw_binary_logits,
)

SEED = 42
CUTOFFS = (5, 10, 15, 20, 25)
FEATURES = ABLATIONS["strategy_adds_tyres_pits"]
FEATURE_PATH = Path("data/experiments/b004/features.parquet")
FEATURE_MANIFEST_PATH = Path("data/experiments/b004/features.manifest.json")
FINAL_COMPARISON_PATH = Path("data/experiments/b004/candidate-test.json")
OUTPUT_ROOT = Path("data/experiments/b005/exports")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_export() -> dict[str, object]:
    feature_manifest = json.loads(FEATURE_MANIFEST_PATH.read_text())
    expected_schema = "b004-cutoff-features-v2"
    if feature_manifest.get("feature_schema") != expected_schema:
        raise ValueError("unexpected B-004 feature schema")
    spec = {
        "experiment_id": "B-005-local-candidate-export-v1",
        "candidate": "logistic regression with strategy features and 2023 Platt calibration",
        "feature_schema": expected_schema,
        "features": FEATURES,
        "fit_seasons": [2019, 2020, 2021, 2022],
        "calibration_seasons": [2023],
        "validation_for_parity_and_resource_measurement": [2024],
        "test_seasons_excluded_from_export_fit": [2025, 2026],
        "seed": SEED,
    }
    version = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    output = OUTPUT_ROOT / f"b005-candidate-{version}"
    output.mkdir(parents=True, exist_ok=True)

    fit = pd.read_parquet(FEATURE_PATH, filters=[("season", "<=", 2022)])
    calibration = pd.read_parquet(FEATURE_PATH, filters=[("season", "==", 2023)])
    validation = pd.read_parquet(FEATURE_PATH, filters=[("season", "==", 2024)])
    model_factory = make_models()
    if "logistic" not in model_factory:
        raise RuntimeError("logistic candidate model is unavailable")

    exports: dict[str, dict[str, object]] = {}
    inference_samples: list[tuple[object, pd.DataFrame]] = []
    total_train_seconds = 0.0
    for cutoff in CUTOFFS:
        train_rows = fit.loc[fit.cutoff_lap.eq(cutoff)].copy()
        calibration_rows = calibration.loc[calibration.cutoff_lap.eq(cutoff)].copy()
        validation_rows = validation.loc[validation.cutoff_lap.eq(cutoff)].copy()
        if train_rows.target_winner.nunique() != 2 or calibration_rows.target_winner.nunique() != 2:
            raise ValueError(f"cutoff {cutoff} has no two-class fit/calibration data")
        start = time.perf_counter()
        model = model_factory["logistic"]
        model.fit(train_rows[FEATURES], train_rows.target_winner.astype(int))
        calibration_logits = raw_binary_logits(model, calibration_rows, FEATURES)
        calibrator = fit_platt_calibrator(
            calibration_logits, calibration_rows.target_winner.astype(int), seed=SEED,
        )
        fit_seconds = time.perf_counter() - start
        total_train_seconds += fit_seconds

        export_path = output / f"winner-lap-{cutoff}.joblib"
        bundle = {
            "model": model,
            "calibrator": calibrator,
            "feature_columns": FEATURES,
            "cutoff_lap": cutoff,
            "candidate": spec["candidate"],
            "fit_seasons": spec["fit_seasons"],
            "calibration_seasons": spec["calibration_seasons"],
            "feature_schema": expected_schema,
            "seed": SEED,
        }
        joblib.dump(bundle, export_path, compress=3)
        loaded = joblib.load(export_path)

        # Parity uses a deterministic validation slice only. These records
        # are not used to fit the base model or its calibrator.
        sort_columns = ["event_id", "driver_id"] if "event_id" in validation_rows else ["season", "round", "driver_id"]
        validation_rows = validation_rows.sort_values(sort_columns).head(256)
        live_logits = raw_binary_logits(model, validation_rows, FEATURES)
        loaded_logits = raw_binary_logits(loaded["model"], validation_rows, FEATURES)
        live_prob = calibrator.predict_proba(live_logits.reshape(-1, 1))[:, 1]
        loaded_prob = loaded["calibrator"].predict_proba(loaded_logits.reshape(-1, 1))[:, 1]
        max_raw_error = float(np.max(np.abs(live_logits - loaded_logits))) if len(live_logits) else 0.0
        max_probability_error = float(np.max(np.abs(live_prob - loaded_prob))) if len(live_prob) else 0.0
        if not np.allclose(live_logits, loaded_logits, rtol=0, atol=1e-12):
            raise AssertionError(f"serialized raw-logit parity failed at cutoff {cutoff}")
        if not np.allclose(live_prob, loaded_prob, rtol=0, atol=1e-12):
            raise AssertionError(f"serialized calibrated-probability parity failed at cutoff {cutoff}")

        test_field = validation.loc[validation.cutoff_lap.eq(cutoff)]
        for _, race in test_field.groupby("event_id", sort=True):
            inference_samples.append((loaded, race[FEATURES]))
        exports[str(cutoff)] = {
            "path": export_path.name,
            "sha256": sha256(export_path),
            "size_bytes": export_path.stat().st_size,
            "fit_rows": len(train_rows),
            "calibration_rows": len(calibration_rows),
            "parity_validation_rows": len(validation_rows),
            "max_raw_logit_abs_error": max_raw_error,
            "max_calibrated_probability_abs_error": max_probability_error,
            "fit_and_calibration_seconds": fit_seconds,
        }

    # Measure one complete race-field score pass from each serialized bundle;
    # repeat 25 times on validation fields to report per-race latency spread.
    inference_ms: list[float] = []
    for _ in range(25):
        for bundle, field in inference_samples:
            start = time.perf_counter()
            logits = raw_binary_logits(bundle["model"], field, FEATURES)
            bundle["calibrator"].predict_proba(logits.reshape(-1, 1))[:, 1]
            inference_ms.append((time.perf_counter() - start) * 1000)
    resource_maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) if resource else None
    resource_unit = "bytes" if sys.platform == "darwin" else "kibibytes"
    result: dict[str, object] = {
        **spec,
        "artifact_version": output.name,
        "source_manifest": feature_manifest,
        "models": exports,
        "training_and_calibration_seconds_total": total_train_seconds,
        "artifact_size_bytes_total": sum(int(item["size_bytes"]) for item in exports.values()),
        "validation_race_field_inference_ms": {
            "samples": len(inference_ms),
            "p50": float(np.quantile(inference_ms, 0.50)),
            "p95": float(np.quantile(inference_ms, 0.95)),
            "max": float(np.max(inference_ms)),
        },
        "process_max_rss": {"value": resource_maxrss, "unit": resource_unit},
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "activation_status": "local research candidate; not activated or published",
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    test_results = json.loads(FINAL_COMPARISON_PATH.read_text())["paired_comparison"]["combined"]
    card = f"""# Model card draft · {output.name}

## Intended use

Research comparison of race-winner probabilities after laps 5, 10, 15, 20, and 25. This is a local research artifact; it is not wired to serving or product inference.

## Candidate

- Logistic regression with position, gap, pace, sector, tyre, stint, and pit features.
- Base models fit on 2019–2022; per-cutoff Platt calibrators fit on 2023.
- Feature schema: `{expected_schema}`. Random seed: `{SEED}`.
- Validation: 2024. One-time final comparison: 2025–2026 against saved B-003 logistic models.

## Final comparison

- Paired races: {test_results['paired_races']}; paired event/cutoff scores: {test_results['paired_event_cutoffs']}.
- Candidate vs B-003 log loss: {test_results['candidate_mean_metrics']['log_loss']:.4f} vs {test_results['incumbent_mean_metrics']['log_loss']:.4f}; delta {test_results['delta_log_loss']:.4f}, 95% race-cluster CI {test_results['delta_log_loss_race_cluster_95ci']}.
- Candidate vs B-003 multiclass Brier: {test_results['candidate_mean_metrics']['multiclass_brier']:.4f} vs {test_results['incumbent_mean_metrics']['multiclass_brier']:.4f}; delta {test_results['delta_multiclass_brier']:.4f}, 95% race-cluster CI {test_results['delta_multiclass_brier_race_cluster_95ci']}.
- Top-1: {test_results['candidate_mean_metrics']['top1_accuracy']:.4f} vs {test_results['incumbent_mean_metrics']['top1_accuracy']:.4f}; ECE: {test_results['candidate_ece_10bin']:.4f} vs {test_results['incumbent_ece_10bin']:.4f}.
- The 2026-only proper-score confidence intervals include zero and calibration error is higher than the incumbent. Results are uncertain by season.

## Quality, limitations, and resources

- Serialized model/calibrator numerical parity was checked on deterministic 2024 validation rows; the maximum errors and per-cutoff sample counts are recorded in `manifest.json`.
- Total artifact size is {result['artifact_size_bytes_total']} bytes. Training plus calibration took {total_train_seconds:.3f} seconds. Validation race-field inference p50/p95 was {result['validation_race_field_inference_ms']['p50']:.3f}/{result['validation_race_field_inference_ms']['p95']:.3f} ms on this machine.
- Training data are historical F1 timing and race-state records with documented source-level gaps. Feature availability and clock alignment vary by season; weather and race-control groups were excluded from this candidate.
- Validation/test seasons are small and the 2026 calibration result is poor relative to the incumbent. This model must not be treated as a production forecast.
- LightGBM and CatBoost were unavailable in the comparison environment.

## Status

Local export only. No activation, release, or publication is authorized by this card draft.
"""
    (output / "model_card_draft.md").write_text(card)
    return result


if __name__ == "__main__":
    result = run_export()
    print(json.dumps({
        "artifact_version": result["artifact_version"],
        "models": result["models"],
        "training_and_calibration_seconds_total": result["training_and_calibration_seconds_total"],
        "artifact_size_bytes_total": result["artifact_size_bytes_total"],
        "validation_race_field_inference_ms": result["validation_race_field_inference_ms"],
        "process_max_rss": result["process_max_rss"],
    }, indent=2))
