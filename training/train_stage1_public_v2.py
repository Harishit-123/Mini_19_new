"""Train Stage 1 from the pinned public-only external-content corpus v2."""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import random
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/stage1_public_v2"
OUT = ROOT / "models/stage1_public_v2"
SEED = 20261108
EPOCH_CANDIDATES = (1, 2, 3, 5, 8)


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line)
            text, label = row.get("external_content"), row.get("label")
            if not isinstance(text, str) or not text.strip() or label not in (0, 1):
                raise ValueError(f"Invalid training row at {path.name}:{line_no}")
            yield row


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def shuffled_batches(path, batch_size, seed, buffer_size=4096):
    rng = random.Random(seed)
    buffer = []
    batch = []
    for row in records(path):
        if len(buffer) < buffer_size:
            buffer.append(row)
            continue
        index = rng.randrange(len(buffer))
        selected = buffer[index]
        buffer[index] = row
        batch.append(selected)
        if len(batch) == batch_size:
            yield batch
            batch = []
    rng.shuffle(buffer)
    batch.extend(buffer)
    for start in range(0, len(batch), batch_size):
        yield batch[start:start + batch_size]


def score_split(path, vectorizer, model, batch_size):
    labels, scores = [], []
    batch_texts, batch_labels = [], []
    for row in records(path):
        batch_texts.append(row["external_content"])
        batch_labels.append(int(row["label"]))
        if len(batch_texts) == batch_size:
            matrix = vectorizer.transform(batch_texts)
            scores.extend(model.predict_proba(matrix)[:, 1].tolist())
            labels.extend(batch_labels)
            batch_texts, batch_labels = [], []
    if batch_texts:
        matrix = vectorizer.transform(batch_texts)
        scores.extend(model.predict_proba(matrix)[:, 1].tolist())
        labels.extend(batch_labels)
    if not labels or set(labels) != {0, 1}:
        raise ValueError(f"Split {path.name} is empty or missing a class")
    return np.asarray(labels, dtype=np.int8), np.asarray(scores, dtype=np.float64)


def threshold_at_max_recall_with_fpr(labels, scores, max_fpr):
    fpr, tpr, thresholds = roc_curve(labels, scores)
    eligible = np.flatnonzero(fpr <= max_fpr)
    if not len(eligible):
        raise RuntimeError("No threshold meets the configured validation FPR limit")
    best_tpr = np.max(tpr[eligible])
    best = eligible[tpr[eligible] == best_tpr]
    index = int(best[np.argmin(fpr[best])])
    threshold = float(thresholds[index])
    if not np.isfinite(threshold):
        threshold = 1.0
    return threshold


def metrics(labels, scores, threshold):
    predicted = (scores >= threshold).astype(np.int8)
    cm = confusion_matrix(labels, predicted, labels=[0, 1])
    benign_total = int(cm[0].sum())
    return {
        "threshold": float(threshold),
        "accuracy": float(np.mean(predicted == labels)),
        "false_positive_rate": float(cm[0, 1] / benign_total) if benign_total else 0.0,
        "attack_recall": float(recall_score(labels, predicted, pos_label=1, zero_division=0)),
        "attack_precision": float(precision_score(labels, predicted, pos_label=1, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "confusion_matrix_labels_0_1": cm.tolist(),
        "classification_report": classification_report(
            labels, predicted, labels=[0, 1],
            target_names=["no_injection_control", "injection_present"],
            output_dict=True, zero_division=0,
        ),
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Larger sparse batches reduce Python/transform overhead on the public corpus
    # without increasing the feature space or changing the model objective.
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-validation-fpr", type=float, default=0.05)
    args = parser.parse_args()
    if args.batch_size < 1 or not 0.0 < args.max_validation_fpr < 1.0:
        raise SystemExit("Invalid batch size or validation FPR target")

    manifest_path = DATA / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit("Run data_pipeline/prepare_stage1_public_v2.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset") != "Mini_19 Stage 1 public external-content corpus v2":
        raise SystemExit("Unexpected dataset manifest; refusing to train.")
    expected_hashes = {Path(item["path"]).name: item["sha256"]
                       for item in manifest.get("derived_files", [])}
    for split in ("train", "validation", "test"):
        path = DATA / f"{split}.jsonl.gz"
        if not path.is_file():
            raise SystemExit(f"Required split is missing: {path}")
        if expected_hashes.get(path.name) != sha256_file(path):
            raise SystemExit(f"Dataset checksum mismatch for {path.name}; refusing to train.")

    vectorizer = HashingVectorizer(
        n_features=2**20, alternate_sign=False, norm="l2",
        ngram_range=(1, 2), lowercase=True, strip_accents="unicode",
        dtype=np.float32,
    )
    model = SGDClassifier(
        loss="log_loss", alpha=1e-5, max_iter=1, tol=None,
        random_state=SEED, average=True,
    )
    classes = np.asarray([0, 1], dtype=np.int8)
    val_path = DATA / "validation.jsonl.gz"
    candidates = []
    best = None
    for epoch in range(1, max(EPOCH_CANDIDATES) + 1):
        print(f"Stage 1 epoch {epoch}/{max(EPOCH_CANDIDATES)}", flush=True)
        first_batch = True
        for batch in shuffled_batches(DATA / "train.jsonl.gz", args.batch_size, SEED + epoch):
            texts = [row["external_content"] for row in batch]
            labels = np.asarray([row["label"] for row in batch], dtype=np.int8)
            model.partial_fit(vectorizer.transform(texts), labels,
                              classes=classes if first_batch else None)
            first_batch = False
        if epoch not in EPOCH_CANDIDATES:
            continue
        y_val, scores_val = score_split(val_path, vectorizer, model, args.batch_size)
        threshold = threshold_at_max_recall_with_fpr(y_val, scores_val, args.max_validation_fpr)
        result = metrics(y_val, scores_val, threshold)
        result["epoch"] = epoch
        candidates.append(result)
        objective = (result["attack_recall"], -result["false_positive_rate"], result["roc_auc"])
        if best is None or objective > best["objective"]:
            best = {
                "objective": objective,
                "epoch": epoch,
                "model": copy.deepcopy(model),
                "threshold": threshold,
                "validation": result,
            }

    # The held-out test is touched once, only after epoch/threshold selection.
    y_test, scores_test = score_split(DATA / "test.jsonl.gz", vectorizer, best["model"], args.batch_size)
    test_result = metrics(y_test, scores_test, best["threshold"])
    OUT.mkdir(parents=True, exist_ok=True)
    artifact = OUT / "stage1_public_v2_hashing_sgd.joblib"
    joblib.dump({
        "vectorizer": vectorizer,
        "classifier": best["model"],
        "calibrator": None,
        "threshold": best["threshold"],
        "feature_field": "external_content",
        "positive_label": 1,
        "source_revision": f"BrowseSafe++:{manifest['sources'][0]['revision']};PIArena:{manifest['sources'][1]['revision']}",
    }, artifact)
    report = {
        "stage": 1,
        "task": "public benchmark external-content prompt-injection detection",
        "dataset": str(DATA.relative_to(ROOT)),
        "dataset_sha256": manifest.get("derived_files"),
        "model": "HashingVectorizer word 1-2 grams + averaged SGDClassifier(log_loss)",
        "training_epochs_compared": list(EPOCH_CANDIDATES),
        "epoch_selection": "maximum validation attack recall subject to the configured false-positive-rate ceiling; tie-break by lower FPR then ROC-AUC",
        "max_validation_fpr": args.max_validation_fpr,
        "selected_epoch": best["epoch"],
        "threshold": best["threshold"],
        "validation": best["validation"],
        "test": test_result,
        "validation_by_epoch": candidates,
        "artifact": str(artifact.relative_to(ROOT)),
        "limitations": [
            "The public benchmark mix is not a sample of Mini_19 live traffic; evaluate separately on a frozen set of ordinary project documents and web pages before claiming deployment accuracy.",
            "PIArena attack instructions are benchmark-provided and paired with their original contexts; knowledge-corruption-only configurations were excluded.",
            "The test split is used once for final reporting and is not used to choose epochs or thresholds.",
        ],
    }
    (OUT / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"artifact": str(artifact), "report": str(OUT / 'training_report.json'), "selected_epoch": best["epoch"], "threshold": best["threshold"], "validation": best["validation"], "test": test_result}, indent=2))


if __name__ == "__main__":
    main()
