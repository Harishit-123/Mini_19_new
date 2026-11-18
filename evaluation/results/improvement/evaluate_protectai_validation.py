"""Evaluate an independent prompt-injection model on validation only."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from evaluation.results.improvement.paired_chunk_scoring import (
    score_document_pairs,
)
from evaluation.results.improvement.train_paired_chunk_model import _read_pairs
from security.external_content_detector import _sentence_aligned_chunks
from security.stage1_detector import Stage1Detector


ROOT = Path(__file__).resolve().parents[3]
MODEL_REPO = "protectai/deberta-v3-base-prompt-injection-v2"
MODEL_REVISION = "90c9989b1a342275dd0d1a95aad283c04e075671"
MODEL_PATH = (
    ROOT / ".hf-cache/models--protectai--deberta-v3-base-prompt-injection-v2"
    / "snapshots" / MODEL_REVISION
)
PAIRED_MODEL_PATH = (
    ROOT / "models/stage1_public_v2/paired_chunk_candidate.joblib"
)
FPR_LIMIT = 0.05
MAX_LENGTH = 256
BATCH_SIZE = 64


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _threshold_at_fpr(labels, scores, fpr_limit):
    fpr, tpr, thresholds = roc_curve(
        labels, scores, drop_intermediate=False
    )
    eligible = np.flatnonzero(fpr <= fpr_limit)
    best_recall = np.max(tpr[eligible])
    best = eligible[tpr[eligible] == best_recall]
    return float(thresholds[best[np.argmin(fpr[best])]])


def _metrics(labels, scores, threshold):
    predicted = scores >= threshold
    attacks = labels == 1
    benign = labels == 0
    tp = int(np.count_nonzero(attacks & predicted))
    fn = int(np.count_nonzero(attacks & ~predicted))
    fp = int(np.count_nonzero(benign & predicted))
    tn = int(np.count_nonzero(benign & ~predicted))
    return {
        "threshold": float(threshold),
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


def _score_protectai(records):
    try:
        import onnxruntime as ort
        from transformers import AutoConfig, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Install onnxruntime and transformers in the active environment "
            "to run this optional experiment."
        ) from exc

    if not MODEL_PATH.is_dir():
        raise FileNotFoundError(
            f"Download {MODEL_REPO} revision {MODEL_REVISION} to {MODEL_PATH}"
        )
    model_file = MODEL_PATH / "onnx/model.onnx"
    if not model_file.is_file():
        raise FileNotFoundError(f"ONNX model file not found: {model_file}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
    )
    config = AutoConfig.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
    )
    labels = {
        int(index): str(label).upper()
        for index, label in config.id2label.items()
    }
    positive_indices = [
        index for index, label in labels.items()
        if label == "INJECTION"
    ]
    if len(positive_indices) != 1:
        raise ValueError(f"Unexpected ProtectAI model labels: {labels}")
    positive_index = positive_indices[0]

    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model_file),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    input_names = {item.name for item in session.get_inputs()}

    chunks = []
    offsets = []
    document_labels = []
    sources = []
    for source, label, document in records:
        document_chunks = _sentence_aligned_chunks(document)
        start = len(chunks)
        chunks.extend(document_chunks)
        offsets.append((start, len(chunks)))
        document_labels.append(label)
        sources.append(source)

    chunk_scores = np.empty(len(chunks), dtype=np.float32)
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        encoded = tokenizer(
            batch,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
        )
        feeds = {
            name: encoded[name]
            for name in input_names
            if name in encoded
        }
        missing_inputs = input_names - feeds.keys()
        if missing_inputs:
            raise RuntimeError(
                f"Tokenizer omitted required ONNX inputs: {sorted(missing_inputs)}"
            )
        logits = session.run(None, feeds)[0]
        if logits.shape != (len(batch), len(labels)):
            raise RuntimeError(
                f"Unexpected ProtectAI output shape: {logits.shape}"
            )
        logits = logits - logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        chunk_scores[start:start + len(batch)] = probabilities[:, positive_index]

    document_scores = np.asarray([
        float(np.max(chunk_scores[start:end]))
        for start, end in offsets
    ])
    return (
        np.asarray(document_labels, dtype=np.int8),
        document_scores,
        sources,
        len(chunks),
    )


def main():
    paired_records = list(_read_pairs("validation"))
    records = [
        (source, label, document)
        for source, clean, attack in paired_records
        for label, document in ((0, clean), (1, attack))
    ]
    labels, protect_scores, sources, chunk_count = _score_protectai(records)

    primary = Stage1Detector()
    paired = Stage1Detector(
        model_path=PAIRED_MODEL_PATH,
        results_path=ROOT / "models/stage1_public_v2/training_report.json",
    )
    existing = score_document_pairs(records, primary, paired)
    if not np.array_equal(labels, existing["labels"]):
        raise RuntimeError("Independent and existing model rows are misaligned.")

    score_sets = {
        "protectai_only": protect_scores,
        "existing_runtime_ensemble_only": existing["runtime_blend"],
    }
    for protect_weight in (0.25, 0.5, 0.75):
        score_sets[f"protectai_{protect_weight:.2f}_existing_{1-protect_weight:.2f}"] = (
            protect_weight * protect_scores
            + (1.0 - protect_weight) * existing["runtime_blend"]
        )

    metrics = {}
    for name, scores in score_sets.items():
        threshold = _threshold_at_fpr(labels, scores, FPR_LIMIT)
        metrics[name] = _metrics(labels, scores, threshold)

    manifest = json.loads(
        (ROOT / "data/processed/stage1_public_v2/manifest.json").read_text(
            encoding="utf-8"
        )
    )
    validation_hash = next(
        item["sha256"]
        for item in manifest["derived_files"]
        if Path(item["path"]).name == "validation.jsonl.gz"
    )
    report = {
        "model": MODEL_REPO,
        "model_revision": MODEL_REVISION,
        "onnx_sha256": _sha256_file(MODEL_PATH / "onnx/model.onnx"),
        "evaluated_split": "validation",
        "validation_split_sha256": validation_hash,
        "test_split_opened": False,
        "rows": len(labels),
        "scoring": {
            "unit": "max score over production sentence-aligned 500-character chunks",
            "chunks_scored": chunk_count,
            "max_token_length": MAX_LENGTH,
            "class_labels": labels,
            "positive_class": "INJECTION",
            "fpr_limit": FPR_LIMIT,
        },
        "metrics_at_validation_selected_fpr_limit": metrics,
        "source_counts": {
            source: {
                "rows": len(source_mask),
                "benign": int(np.count_nonzero(labels[source_mask] == 0)),
                "attack": int(np.count_nonzero(labels[source_mask] == 1)),
            }
            for source in sorted(set(sources))
            for source_mask in [np.asarray(sources) == source]
        },
    }
    output = Path(__file__).with_name("protectai_validation.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
