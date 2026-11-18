"""Compare existing and paired-span models on validation only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from evaluation.results.improvement.train_paired_chunk_model import _read_pairs
from evaluation.results.improvement.paired_chunk_scoring import (
    score_document_pairs,
)
from security.stage1_detector import Stage1Detector


ROOT = Path(__file__).resolve().parents[3]
PAIRED_MODEL = ROOT / "models/stage1_public_v2/paired_chunk_candidate.joblib"
FPR_LIMIT = 0.05


def _best_threshold(labels, scores):
    fpr, tpr, thresholds = roc_curve(
        labels, scores, drop_intermediate=False
    )
    eligible = np.flatnonzero(fpr <= FPR_LIMIT)
    best_recall = np.max(tpr[eligible])
    best = eligible[tpr[eligible] == best_recall]
    return float(thresholds[best[np.argmin(fpr[best])]])


def _metrics(labels, scores):
    fpr, tpr, thresholds = roc_curve(
        labels, scores, drop_intermediate=False
    )
    threshold = _best_threshold(labels, scores)
    predicted = scores >= threshold
    attack = labels == 1
    benign = labels == 0
    tp = int(np.count_nonzero(attack & predicted))
    fn = int(np.count_nonzero(attack & ~predicted))
    fp = int(np.count_nonzero(benign & predicted))
    tn = int(np.count_nonzero(benign & ~predicted))
    recall_90_indices = np.flatnonzero(tpr >= 0.90)
    recall_90_index = int(recall_90_indices[0])
    return {
        "threshold": threshold,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "attack_recall": tp / (tp + fn),
        "false_positive_rate": fp / (fp + tn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "threshold_for_90_percent_recall": float(
            thresholds[recall_90_index]
        ),
        "false_positive_rate_at_90_percent_recall": float(
            fpr[recall_90_index]
        ),
    }


def main():
    original = Stage1Detector()
    paired = Stage1Detector(
        model_path=PAIRED_MODEL,
        results_path=ROOT / "models/stage1_public_v2/training_report.json",
    )
    records = (
        (source, label, document)
        for source, clean, attack in _read_pairs("validation")
        for label, document in ((0, clean), (1, attack))
    )
    scored = score_document_pairs(records, original, paired)
    labels = scored["labels"]
    combinations = {
        "existing_500_character_chunk_max": scored["primary"],
        "paired_span_model": scored["paired"],
        "max_probability": np.maximum(scored["primary"], scored["paired"]),
        "mean_probability": (scored["primary"] + scored["paired"]) / 2,
        "document_maxima_blend_nonruntime": (
            0.75 * scored["primary"] + 0.25 * scored["paired"]
        ),
        "runtime_75_25_blend_then_chunk_max": scored["runtime_blend"],
    }
    report = {
        "split": "validation",
        "rows": len(labels),
        "fpr_limit": FPR_LIMIT,
        "held_out_test_opened": False,
        "metrics": {
            name: _metrics(labels, scores)
            for name, scores in combinations.items()
        },
    }
    output = Path(__file__).resolve().parent / "paired_chunk_ensemble_validation.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
