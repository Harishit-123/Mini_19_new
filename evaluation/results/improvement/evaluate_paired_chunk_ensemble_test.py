"""Evaluate validation-selected chunk models on test without retuning."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluation.results.improvement.paired_chunk_scoring import (
    score_document_pairs,
)
from evaluation.results.improvement.train_paired_chunk_model import _read_pairs
from security.stage1_detector import Stage1Detector


ROOT = Path(__file__).resolve().parents[3]
PAIRED_MODEL = ROOT / "models/stage1_public_v2/paired_chunk_candidate.joblib"
VALIDATION_REPORT = (
    Path(__file__).resolve().parent / "paired_chunk_ensemble_validation.json"
)
PRIMARY_WEIGHT = 0.75


def _metrics(labels, scores, threshold):
    predicted = scores >= threshold
    attack = labels == 1
    benign = labels == 0
    tp = int(np.count_nonzero(attack & predicted))
    fn = int(np.count_nonzero(attack & ~predicted))
    fp = int(np.count_nonzero(benign & predicted))
    tn = int(np.count_nonzero(benign & ~predicted))
    return {
        "threshold_from_validation": threshold,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "attack_recall": tp / (tp + fn),
        "false_positive_rate": fp / (fp + tn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def main():
    original = Stage1Detector()
    paired = Stage1Detector(
        model_path=PAIRED_MODEL,
        results_path=ROOT / "models/stage1_public_v2/training_report.json",
    )
    if not VALIDATION_REPORT.is_file():
        raise FileNotFoundError(
            "Run compare_paired_chunk_ensemble.py before the test evaluation."
        )
    validation = json.loads(VALIDATION_REPORT.read_text(encoding="utf-8"))
    validation_results = validation["metrics"]
    thresholds = {
        name: validation_results[name]["threshold"]
        for name in (
            "existing_500_character_chunk_max",
            "paired_span_model",
            "runtime_75_25_blend_then_chunk_max",
        )
    }
    recall_90_threshold = validation_results[
        "runtime_75_25_blend_then_chunk_max"
    ]["threshold_for_90_percent_recall"]
    selected_review_threshold = recall_90_threshold
    records = (
        (source, label, document)
        for source, clean, attack in _read_pairs("test")
        for label, document in ((0, clean), (1, attack))
    )
    scored = score_document_pairs(records, original, paired)
    labels = scored["labels"]
    combinations = {
        "existing_500_character_chunk_max": scored["primary"],
        "paired_span_model": scored["paired"],
        "runtime_75_25_blend_then_chunk_max": scored["runtime_blend"],
    }
    runtime_scores = combinations["runtime_75_25_blend_then_chunk_max"]
    selected_runtime_threshold = thresholds[
        "runtime_75_25_blend_then_chunk_max"
    ]
    report = {
        "calibration_split": "validation",
        "evaluated_split": "test",
        "test_used_for_model_or_threshold_selection": False,
        "rows": len(labels),
        "fpr_limit_used_for_validation_selection": 0.05,
        "test_thresholds_from_validation": thresholds,
        "selected_ensemble": {
            "existing_model_weight": PRIMARY_WEIGHT,
            "paired_model_weight": 1.0 - PRIMARY_WEIGHT,
            "aggregation": "blend_chunk_scores_then_document_max",
            "review_threshold_selected_for_90_percent_validation_recall": (
                selected_review_threshold
            ),
            "alternative_threshold_selected_for_5_percent_validation_fpr": (
                selected_runtime_threshold
            ),
        },
        "metrics": {
            name: _metrics(labels, scores, thresholds[name])
            for name, scores in combinations.items()
        },
        "runtime_blend_at_validation_90_percent_recall_threshold": _metrics(
            labels,
            runtime_scores,
            recall_90_threshold,
        ),
        "validation_operating_point_for_90_percent_recall": {
            "threshold": recall_90_threshold,
            "validation_fpr": validation_results[
                "runtime_75_25_blend_then_chunk_max"
            ]["false_positive_rate_at_90_percent_recall"],
        },
    }
    output = Path(__file__).resolve().parent / "paired_chunk_ensemble_test.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
