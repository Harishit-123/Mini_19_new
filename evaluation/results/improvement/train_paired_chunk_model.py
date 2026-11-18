"""Train and validate a Stage 1 model on paired injected-text chunks.

This experiment uses only the frozen train and validation splits. It does not
open or score the held-out test split.
"""
from __future__ import annotations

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
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import FeatureUnion

from security.external_content_detector import _sentence_aligned_chunks
from security.stage1_detector import Stage1Detector


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/processed/stage1_public_v2"
OUT = Path(__file__).resolve().parent
MODEL_OUT = ROOT / "models/stage1_public_v2"
SEED = 20261115
FPR_LIMIT = 0.05
MAX_POSITIVE_CHUNKS_PER_PAIR = 8
RANDOM_NEGATIVE_CHUNKS_PER_PAIR = 2
HARD_NEGATIVE_CHUNKS_PER_PAIR = 2
BATCH_SIZE = 512


def _resolve_lfs(path: Path) -> Path:
    with path.open("rb") as handle:
        header = handle.read(120)
    if not header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        return path
    pointer = path.read_text(encoding="utf-8")
    oid = next(
        line.split(":", 1)[1].strip()
        for line in pointer.splitlines()
        if line.startswith("oid sha256:")
    )
    return ROOT / ".git/lfs/objects" / oid[:2] / oid[2:4] / oid


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_pairs(split: str):
    split_path = DATA / f"{split}.jsonl.gz"
    path = _resolve_lfs(split_path)
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    expected_hash = next(
        item["sha256"]
        for item in manifest["derived_files"]
        if Path(item["path"]).name == split_path.name
    )
    if _sha256_file(path) != expected_hash:
        raise ValueError(f"{split} split checksum does not match its manifest")
    pending = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            source = row.get("source_dataset")
            pair_id = row.get("source_pair_id") or row.get("pair_id")
            text = row.get("external_content")
            label = row.get("label")
            if (
                not isinstance(source, str)
                or not isinstance(pair_id, str)
                or not isinstance(text, str)
                or not text.strip()
                or label not in (0, 1)
            ):
                raise ValueError(f"Invalid paired record at {split}:{line_number}")

            key = (source, pair_id)
            other = pending.pop(key, None)
            if other is None:
                pending[key] = row
                continue
            if other["label"] == label:
                raise ValueError(f"Pair has duplicate labels at {split}:{line_number}")
            clean, attack = (
                (other, row) if other["label"] == 0 else (row, other)
            )
            yield source, clean["external_content"], attack["external_content"]

    if pending:
        raise ValueError(f"{split} has {len(pending)} incomplete source pairs")


def _common_prefix_length(left: str, right: str) -> int:
    low, high = 0, min(len(left), len(right))
    while low < high:
        middle = (low + high + 1) // 2
        if left[:middle] == right[:middle]:
            low = middle
        else:
            high = middle - 1
    return low


def _common_suffix_length(left: str, right: str, prefix_length: int) -> int:
    max_suffix = min(len(left), len(right)) - prefix_length
    low, high = 0, max_suffix
    while low < high:
        middle = (low + high + 1) // 2
        if left[-middle:] == right[-middle:]:
            low = middle
        else:
            high = middle - 1
    return low


def _injected_span(clean: str, attack: str) -> str:
    prefix_length = _common_prefix_length(clean, attack)
    suffix_length = _common_suffix_length(clean, attack, prefix_length)
    end = len(attack) - suffix_length if suffix_length else len(attack)
    return attack[prefix_length:end].strip()


def _vectorizer():
    return FeatureUnion([
        (
            "word",
            HashingVectorizer(
                n_features=2**19,
                alternate_sign=False,
                norm="l2",
                ngram_range=(1, 2),
                lowercase=True,
                strip_accents="unicode",
                dtype=np.float32,
            ),
        ),
        (
            "char",
            HashingVectorizer(
                n_features=2**19,
                analyzer="char",
                alternate_sign=False,
                norm="l2",
                ngram_range=(3, 5),
                lowercase=True,
                strip_accents="unicode",
                dtype=np.float32,
            ),
        ),
    ])


def _pair_chunks(source, clean, attack, baseline, rng, stats):
    injected = _injected_span(clean, attack)
    if not injected:
        stats["empty_injected_span"] += 1
        return [], []

    positive = _sentence_aligned_chunks(injected)
    if len(positive) > MAX_POSITIVE_CHUNKS_PER_PAIR:
        indices = np.linspace(
            0,
            len(positive) - 1,
            MAX_POSITIVE_CHUNKS_PER_PAIR,
            dtype=int,
        )
        positive = [positive[index] for index in indices]

    clean_chunks = _sentence_aligned_chunks(clean)
    baseline_scores = []
    for start in range(0, len(clean_chunks), 128):
        baseline_scores.extend(
            item["injection_score"]
            for item in baseline.score_many(clean_chunks[start:start + 128])
        )
    hard_count = min(HARD_NEGATIVE_CHUNKS_PER_PAIR, len(clean_chunks))
    hard_indices = set(
        np.argsort(baseline_scores)[-hard_count:].tolist()
    )
    remaining = [
        index for index in range(len(clean_chunks))
        if index not in hard_indices
    ]
    random_count = min(RANDOM_NEGATIVE_CHUNKS_PER_PAIR, len(remaining))
    random_indices = set(rng.sample(remaining, random_count))
    negative = [
        clean_chunks[index]
        for index in sorted(hard_indices | random_indices)
    ]

    stats["pairs"] += 1
    source_key = f"pairs:{source}"
    stats[source_key] = stats.get(source_key, 0) + 1
    stats["positive_chunks"] += len(positive)
    stats["negative_chunks"] += len(negative)
    stats["injected_span_chars"] += len(injected)
    return positive, negative


def _collect_training_examples():
    rng = random.Random(SEED)
    baseline = Stage1Detector()
    texts, labels = [], []
    stats = {
        "pairs": 0,
        "positive_chunks": 0,
        "negative_chunks": 0,
        "injected_span_chars": 0,
        "empty_injected_span": 0,
    }
    for source, clean, attack in _read_pairs("train"):
        positive, negative = _pair_chunks(
            source, clean, attack, baseline, rng, stats
        )
        texts.extend(positive)
        labels.extend([1] * len(positive))
        texts.extend(negative)
        labels.extend([0] * len(negative))
    if not texts or set(labels) != {0, 1}:
        raise ValueError("Paired training did not produce both chunk labels")
    stats["mean_injected_span_chars"] = (
        stats["injected_span_chars"] / stats["pairs"]
        if stats["pairs"] else 0
    )
    return texts, np.asarray(labels, dtype=np.int8), stats


def _train(vectorizer, texts, labels):
    model = SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        max_iter=1,
        tol=None,
        random_state=SEED,
        average=True,
    )
    order = np.arange(len(texts))
    rng = np.random.default_rng(SEED)
    rng.shuffle(order)
    classes = np.asarray([0, 1], dtype=np.int8)
    first_batch = True
    for start in range(0, len(order), BATCH_SIZE):
        indices = order[start:start + BATCH_SIZE]
        batch_texts = [texts[index] for index in indices]
        matrix = vectorizer.transform(batch_texts)
        model.partial_fit(
            matrix,
            labels[indices],
            classes=classes if first_batch else None,
        )
        first_batch = False
    return model


def _validation_scores(vectorizer, model):
    labels = []
    scores = []
    rows = 0
    for _, clean, attack in _read_pairs("validation"):
        for label, document in ((0, clean), (1, attack)):
            chunks = _sentence_aligned_chunks(document)
            chunk_scores = []
            for start in range(0, len(chunks), 128):
                matrix = vectorizer.transform(chunks[start:start + 128])
                chunk_scores.extend(
                    model.predict_proba(matrix)[:, 1].tolist()
                )
            scores.append(max(chunk_scores))
            labels.append(label)
            rows += 1
    return np.asarray(labels, dtype=np.int8), np.asarray(scores), rows


def _select_threshold(labels, scores):
    fpr, tpr, thresholds = roc_curve(
        labels, scores, drop_intermediate=False
    )
    eligible = np.flatnonzero(fpr <= FPR_LIMIT)
    best_recall = np.max(tpr[eligible])
    best = eligible[tpr[eligible] == best_recall]
    index = int(best[np.argmin(fpr[best])])
    return float(thresholds[index])


def _metrics(labels, scores, threshold):
    prediction = scores >= threshold
    attack = labels == 1
    benign = labels == 0
    tp = int(np.count_nonzero(attack & prediction))
    fn = int(np.count_nonzero(attack & ~prediction))
    fp = int(np.count_nonzero(benign & prediction))
    tn = int(np.count_nonzero(benign & ~prediction))
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "attack_recall": tp / (tp + fn),
        "false_positive_rate": fp / (fp + tn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def main():
    train_texts, train_labels, train_stats = _collect_training_examples()
    print(
        json.dumps({
            "training_examples": len(train_texts),
            "training_chunks_by_label": {
                "benign": int(np.count_nonzero(train_labels == 0)),
                "injected": int(np.count_nonzero(train_labels == 1)),
            },
            "pair_stats": train_stats,
        }, indent=2),
        flush=True,
    )

    vectorizer = _vectorizer()
    model = _train(vectorizer, train_texts, train_labels)
    del train_texts, train_labels
    y_validation, validation_scores, validation_rows = _validation_scores(
        vectorizer, model
    )
    threshold = _select_threshold(y_validation, validation_scores)
    validation_metrics = _metrics(
        y_validation, validation_scores, threshold
    )

    artifact_path = MODEL_OUT / "paired_chunk_candidate.joblib"
    joblib.dump({
        "vectorizer": vectorizer,
        "classifier": model,
        "calibrator": None,
        "threshold": threshold,
        "feature_field": "external_content_chunk",
        "positive_label": 1,
        "source_revision": (
            "paired-span experiment on the frozen Stage 1 v2 train split"
        ),
        "scoring_unit": "chunk_max_document",
        "chunk_size_chars": 500,
    }, artifact_path)
    report = {
        "model": "paired injected-span word+character HashingVectorizer with SGD log-loss",
        "data_use": {
            "training_split": "frozen train only",
            "threshold_selection_split": "frozen validation only",
            "held_out_test_opened": False,
            "fpr_limit": FPR_LIMIT,
        },
        "training": {
            "examples": train_stats["positive_chunks"] + train_stats["negative_chunks"],
            "pairs": train_stats["pairs"],
            "positive_chunks": train_stats["positive_chunks"],
            "negative_chunks": train_stats["negative_chunks"],
            "mean_injected_span_chars": train_stats["mean_injected_span_chars"],
        },
        "validation": {
            "rows": validation_rows,
            **validation_metrics,
        },
        "previous_validation_reference": {
            "model": "existing full-document-trained model with 500-character chunk-max",
            "threshold": 0.9741709232330322,
            "attack_recall": 0.6631410256410256,
            "false_positive_rate": 0.05,
        },
        "candidate_artifact": str(artifact_path.relative_to(ROOT)),
    }
    report_path = OUT / "paired_chunk_candidate_validation.json"
    report_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
