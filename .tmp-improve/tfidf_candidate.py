"""Candidate Stage 1 model: TF-IDF + logistic regression on the v2 split.

Trains on the same 49,770 training rows, selects the threshold on the 6,240
validation rows at 5% FPR, and scores the 6,390 test rows once. Also evaluates
the chunk-max aggregation used by the 58.56% result.

Writes only evaluation artifacts; the shipped model is untouched.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/stage1_public_v2"
OUT = ROOT / "evaluation/results/improvement"
CHUNK_SIZE = 2000
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def resolve_lfs(path: Path) -> Path:
    header = path.open("rb").read(120)
    if not header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        return path
    oid = next(
        line.split(":", 1)[1].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("oid sha256:")
    )
    return ROOT / ".git/lfs/objects" / oid[:2] / oid[2:4] / oid


def read_rows(split: str):
    texts, labels = [], []
    with gzip.open(resolve_lfs(DATA / f"{split}.jsonl.gz"), "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            texts.append(row["external_content"])
            labels.append(int(row["label"]))
    return texts, np.asarray(labels)


def chunks(text: str, size: int = CHUNK_SIZE):
    pieces = [p.strip() for p in SENTENCE_SPLIT.split(text) if p.strip()]
    out, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > size:
            out.append(current)
            current = piece
        else:
            current = f"{current}\n{piece}" if current else piece
    if current.strip():
        out.append(current)
    return out or [text]


def threshold_at_fpr(labels, scores, target):
    order = np.argsort(-scores)
    labels = labels[order]
    scores = scores[order]
    benign = labels == 0
    total_benign = int(benign.sum())
    allowed = int(np.floor(target * total_benign))
    if allowed == 0:
        return float(np.nextafter(scores[benign].max(), 1.0))
    cumulative = np.cumsum(benign)
    index = int(np.searchsorted(cumulative, allowed, side="left"))
    return float(scores[min(index, len(scores) - 1)])


def metrics(labels, scores, threshold):
    pred = scores >= threshold
    tp = int(((labels == 1) & pred).sum())
    fn = int(((labels == 1) & ~pred).sum())
    fp = int(((labels == 0) & pred).sum())
    tn = int(((labels == 0) & ~pred).sum())
    return {
        "threshold": float(threshold),
        "recall": tp / (tp + fn),
        "fpr": fp / (fp + tn),
        "precision": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else None,
        "accuracy": (tp + tn) / len(labels),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
    }


def main():
    print("loading splits...", flush=True)
    train_texts, train_labels = read_rows("train")
    val_texts, val_labels = read_rows("validation")
    test_texts, test_labels = read_rows("test")
    print(f"train={len(train_texts)} val={len(val_texts)} test={len(test_texts)}", flush=True)

    print("fitting TF-IDF...", flush=True)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=300_000,
        sublinear_tf=True, strip_accents="unicode", lowercase=True,
    )
    train_matrix = vectorizer.fit_transform(train_texts)
    print("training logistic regression...", flush=True)
    model = LogisticRegression(
        C=4.0, class_weight="balanced", max_iter=1000,
        solver="liblinear", random_state=42,
    )
    model.fit(train_matrix, train_labels)

    print("scoring full documents...", flush=True)
    val_scores = model.predict_proba(vectorizer.transform(val_texts))[:, 1]
    test_scores = model.predict_proba(vectorizer.transform(test_texts))[:, 1]
    full_threshold = threshold_at_fpr(val_labels, val_scores, 0.05)
    full = metrics(test_labels, test_scores, full_threshold)

    print("scoring chunk-max...", flush=True)
    val_chunk_scores = np.asarray([
        max(model.predict_proba(vectorizer.transform(chunks(text)))[:, 1])
        for text in val_texts
    ])
    test_chunk_scores = np.asarray([
        max(model.predict_proba(vectorizer.transform(chunks(text)))[:, 1])
        for text in test_texts
    ])
    chunk_threshold = threshold_at_fpr(val_labels, val_chunk_scores, 0.05)
    chunk = metrics(test_labels, test_chunk_scores, chunk_threshold)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tfidf_candidate.json").write_text(json.dumps({
        "model": "TF-IDF word 1-2 + LogisticRegression(C=4, balanced)",
        "train_rows": len(train_texts),
        "full_document": full,
        "chunk_max": {**chunk, "chunk_size": CHUNK_SIZE},
        "validation_thresholds": {"full": full_threshold, "chunk": chunk_threshold},
        "comparison": {
            "shipped_full_document": {"recall": 0.4025, "fpr": 0.0463, "roc_auc": 0.8191},
            "shipped_chunk_max": {"recall": 0.5856, "fpr": 0.0438, "roc_auc": 0.8795},
        },
    }, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# TF-IDF candidate Stage 1",
        "",
        "Same train/validation/test split as the shipped model. Threshold selected on",
        "validation at 5% FPR; test scored once.",
        "",
        "| Method | Recall | FPR | Precision | F1 | ROC-AUC |",
        "|---|---|---|---|---|---|",
        f"| Shipped full document | 40.25% | 4.63% | 89.68% | 0.556 | 0.819 |",
        f"| Shipped chunk-max | 58.56% | 4.38% | 93.04% | 0.719 | 0.879 |",
        f"| TF-IDF full document | {100*full['recall']:.2f}% | {100*full['fpr']:.2f}% | "
        f"{100*full['precision']:.2f}% | {full['f1']:.3f} | {full['roc_auc']:.3f} |",
        f"| TF-IDF chunk-max | {100*chunk['recall']:.2f}% | {100*chunk['fpr']:.2f}% | "
        f"{100*chunk['precision']:.2f}% | {chunk['f1']:.3f} | {chunk['roc_auc']:.3f} |",
        "",
    ]
    (OUT / "TFIDF_CANDIDATE.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
