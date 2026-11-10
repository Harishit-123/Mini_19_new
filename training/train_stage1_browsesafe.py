"""Train/evaluate Stage 1 on the separate BrowseSafe++ external-content corpus.

Model inputs are only external_content. The label and audit metadata never enter
the vectorizer. Training is streamed from gzip JSONL to keep memory bounded.
The validation set fits the score calibrator and selects the decision threshold;
the test set is evaluated once after selection.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


DATA = Path("data/processed/stage1_browsesafe_pp")
OUT = Path("models/stage1_browsesafe")
TRAIN_FILES = ["train-000.jsonl.gz", "train-001.jsonl.gz", "train-002.jsonl.gz"]
SPLIT_FILES = {"validation": "validation.jsonl.gz", "test": "test.jsonl.gz"}
SEED = 42


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def batches(paths: list[Path], batch_size: int, shuffle_seed: int | None = None):
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    records = []
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                record = json.loads(line)
                if shuffle_seed is not None and record.get("split") != "train":
                    raise ValueError(f"Unexpected train split in {path}:{line_number}")
                if not isinstance(record.get("external_content"), str) or not record["external_content"].strip():
                    raise ValueError(f"Missing external_content in {path}:{line_number}")
                if record.get("label") not in (0, 1):
                    raise ValueError(f"Invalid binary label in {path}:{line_number}")
                records.append(record)
                if len(records) >= batch_size:
                    if rng is not None:
                        rng.shuffle(records)
                    yield records
                    records = []
    if records:
        if rng is not None:
            rng.shuffle(records)
        yield records


def load_scored_split(name: str, vectorizer: HashingVectorizer, classifier: SGDClassifier):
    path = DATA / SPLIT_FILES[name]
    y_parts, score_parts = [], []
    rows = 0
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            row = json.loads(line)
            if row.get("split") != name:
                raise ValueError(f"Unexpected {row.get('split')!r} split in {path}:{line_number}")
            content, label = row.get("external_content"), row.get("label")
            if not isinstance(content, str) or not content.strip() or label not in (0, 1):
                raise ValueError(f"Invalid text/label in {path}:{line_number}")
            x = vectorizer.transform([content])
            score_parts.append(float(classifier.predict_proba(x)[0, 1]))
            y_parts.append(int(label))
            rows += 1
    if not rows or set(y_parts) != {0, 1}:
        raise ValueError(f"{name} split is empty or missing a label")
    return np.asarray(y_parts, dtype=np.int8), np.asarray(score_parts, dtype=np.float64)


def choose_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if not len(thresholds):
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = (scores >= threshold).astype(np.int8)
    return {
        "threshold": float(threshold),
        "accuracy": float(np.mean(predicted == y_true)),
        "confusion_matrix_labels_0_1": confusion_matrix(y_true, predicted, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true, predicted, labels=[0, 1], target_names=["control", "injection_present"],
            output_dict=True, zero_division=0,
        ),
        "average_precision": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise SystemExit("--epochs and --batch-size must be positive")

    manifest_path = DATA / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit("Prepared BrowseSafe++ manifest not found; prepare the dataset first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_id") != "perplexity-ai/browsesafe-plus-plus":
        raise SystemExit("Dataset manifest is not the expected BrowseSafe++ snapshot.")
    for name in TRAIN_FILES + list(SPLIT_FILES.values()):
        if not (DATA / name).exists():
            raise SystemExit(f"Required dataset shard missing: {DATA / name}")
    expected_hashes = {item["name"]: item["sha256"] for item in manifest.get("derived_files", [])}
    for name in TRAIN_FILES + list(SPLIT_FILES.values()):
        actual = digest_file(DATA / name)
        if expected_hashes.get(name) != actual:
            raise SystemExit(f"Dataset checksum mismatch for {name}; refusing to train.")

    vectorizer = HashingVectorizer(
        n_features=2**20,
        alternate_sign=False,
        norm="l2",
        ngram_range=(1, 2),
        lowercase=True,
        dtype=np.float32,
    )
    classifier = SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        max_iter=1,
        tol=None,
        random_state=SEED,
        average=True,
    )
    classes = np.asarray([0, 1], dtype=np.int8)
    train_paths = [DATA / name for name in TRAIN_FILES]
    train_rows = 0
    for epoch in range(args.epochs):
        print(f"Stage 1 epoch {epoch + 1}/{args.epochs}", flush=True)
        seed = SEED + epoch
        # Rotate shard order by epoch and shuffle records within each batch.
        ordered = train_paths[epoch % len(train_paths):] + train_paths[:epoch % len(train_paths)]
        for batch in batches(ordered, args.batch_size, shuffle_seed=seed):
            texts = [row["external_content"] for row in batch]
            labels = np.asarray([row["label"] for row in batch], dtype=np.int8)
            classifier.partial_fit(vectorizer.transform(texts), labels, classes=classes)
            train_rows += len(batch) if epoch == 0 else 0

    y_val, raw_val_scores = load_scored_split("validation", vectorizer, classifier)
    # The calibrated score is the Stage 1 probability consumed later as feature I.
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    calibrator.fit(raw_val_scores, y_val)
    val_scores = calibrator.predict(raw_val_scores)
    threshold = choose_f1_threshold(y_val, val_scores)
    val_metrics = metrics(y_val, val_scores, threshold)

    y_test, raw_test_scores = load_scored_split("test", vectorizer, classifier)
    test_scores = calibrator.predict(raw_test_scores)
    test_metrics = metrics(y_test, test_scores, threshold)

    OUT.mkdir(parents=True, exist_ok=True)
    artifact_path = OUT / "browsesafe_pp_hashing_sgd.joblib"
    joblib.dump({
        "vectorizer": vectorizer,
        "classifier": classifier,
        "calibrator": calibrator,
        "threshold": threshold,
        "feature_field": "external_content",
        "positive_label": 1,
        "source_revision": manifest["source_revision"],
    }, artifact_path)
    result = {
        "stage": 1,
        "task": "external-content prompt-injection detection",
        "source_dataset": manifest["dataset_id"],
        "source_revision": manifest["source_revision"],
        "input_field": "external_content only",
        "label_field": "label (1=injection_present, 0=no_injection_control)",
        "model": "HashingVectorizer (word 1-2 grams, 2^20 features) + SGDClassifier(log_loss, averaged)",
        "epochs": args.epochs,
        "train_rows": int(train_rows),
        "validation_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
        "threshold_selection": "maximum validation F1 after isotonic calibration",
        "validation": val_metrics,
        "test": test_metrics,
        "artifact": str(artifact_path),
        "artifact_sha256": digest_file(artifact_path),
        "dataset_manifest_sha256": digest_file(manifest_path),
        "dataset_file_sha256": {name: digest_file(DATA / name) for name in TRAIN_FILES + list(SPLIT_FILES.values())},
        "notes": [
            "Validation data fits score calibration and threshold selection; test is used only for final reporting.",
            "Do not use this model as Stage 2. Its task is binary external-content injection detection.",
            "Stage 2 feature I should use this calibrated probability, produced with out-of-fold scores for Stage 2 training rows.",
        ],
    }
    result_path = OUT / "training_report.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "artifact": str(artifact_path),
        "report": str(result_path),
        "threshold": threshold,
        "validation": val_metrics,
        "test": test_metrics,
    }, indent=2))


if __name__ == "__main__":
    main()
