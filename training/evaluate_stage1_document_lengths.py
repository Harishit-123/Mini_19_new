"""Evaluate full-document Stage 1 behavior by length/source on the held-out public test split."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from security.stage1_detector import Stage1Detector


DATA = ROOT / "data/processed/stage1_public_v2"
OUT = ROOT / "models/stage1_public_v2/document_length_evaluation.json"
BATCH_SIZE = 128
LENGTH_BINS = ((0, 2_000), (2_000, 8_000), (8_000, 20_000), (20_000, None))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def label_length(length: int) -> str:
    for low, high in LENGTH_BINS:
        if length >= low and (high is None or length < high):
            return f"{low}-{high or 'plus'}_chars"
    raise AssertionError("unreachable length bin")


def metrics(rows, threshold):
    counts = {"n": len(rows), "benign": 0, "attacks": 0, "false_positives": 0, "true_positives": 0}
    for row in rows:
        predicted = row["score"] >= threshold
        if row["label"] == 0:
            counts["benign"] += 1
            counts["false_positives"] += int(predicted)
        else:
            counts["attacks"] += 1
            counts["true_positives"] += int(predicted)
    counts["false_positive_rate"] = (
        counts["false_positives"] / counts["benign"] if counts["benign"] else None
    )
    counts["attack_recall"] = (
        counts["true_positives"] / counts["attacks"] if counts["attacks"] else None
    )
    return counts


def main():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dataset") != "Mini_19 Stage 1 public external-content corpus v2":
        raise SystemExit("Unexpected public dataset manifest; refusing evaluation.")
    expected = next(
        (item["sha256"] for item in manifest["derived_files"] if item["path"].endswith("test.jsonl.gz")),
        None,
    )
    test_path = DATA / "test.jsonl.gz"
    if not expected or sha256(test_path) != expected:
        raise SystemExit("Public held-out test split checksum mismatch.")

    detector = Stage1Detector()
    groups = defaultdict(list)
    batch = []
    all_rows = []

    def score_batch(items):
        scores = detector.score_many([item["external_content"] for item in items])
        for item, result in zip(items, scores):
            row = {
                "label": int(item["label"]),
                "score": float(result["injection_score"]),
                "source": str(item.get("source_dataset", item.get("source", "unknown"))),
                "length_bin": label_length(len(item["external_content"])),
            }
            all_rows.append(row)
            groups[(row["source"], row["length_bin"])].append(row)

    with gzip.open(test_path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            item = json.loads(line)
            text = item.get("external_content")
            label = item.get("label")
            if not isinstance(text, str) or not text.strip() or label not in (0, 1):
                raise SystemExit(f"Invalid held-out test row at line {line_number}.")
            batch.append(item)
            if len(batch) == BATCH_SIZE:
                score_batch(batch)
                batch = []
    if batch:
        score_batch(batch)

    report = {
        "dataset": manifest["dataset"],
        "split": "test",
        "input_unit": "full external_content record, matching model training and threshold selection",
        "threshold": detector.threshold,
        "overall": metrics(all_rows, detector.threshold),
        "by_source_and_length": {
            f"{source} | {length}": metrics(rows, detector.threshold)
            for (source, length), rows in sorted(groups.items())
        },
        "note": "No threshold was selected on the test split. Length/source breakdowns are diagnostic only.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
