"""Build a reproducible text-only Stage 1 corpus from cached BrowseSafe++ train data.

The source snapshot is read-only and must already exist in the Hugging Face cache.
Only content_markdown is emitted as model input. Attack metadata is retained for
audit, while split assignment is deterministic and grouped by paired entry IDs.
"""

from __future__ import annotations

import hashlib
import gzip
import io
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import pyarrow.parquet as pq


REVISION = "7674843074bf3b36c0a0209dfd06e03cf47743dd"
SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/datasets--perplexity-ai--browsesafe-plus-plus"
    / "snapshots"
    / REVISION
    / "data"
)
OUT = Path("data/processed/stage1_browsesafe_pp")
SPLIT_THRESHOLDS = (80, 90)  # percentages of pair hashes: train / validation / test


def split_for_pair(pair_id: str) -> str:
    value = int(hashlib.sha256(pair_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if value < SPLIT_THRESHOLDS[0]:
        return "train"
    if value < SPLIT_THRESHOLDS[1]:
        return "validation"
    return "test"


def train_shard_for_pair(pair_id: str) -> int:
    return int(hashlib.sha256(pair_id.encode("utf-8")).hexdigest()[:8], 16) % 3


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    shards = sorted(SNAPSHOT.glob("members-train-*.parquet"))
    if len(shards) != 21:
        raise RuntimeError(f"Expected 21 cached training shards; found {len(shards)} at {SNAPSHOT}")

    OUT.mkdir(parents=True, exist_ok=True)
    output_names = [
        "train-000.jsonl.gz", "train-001.jsonl.gz", "train-002.jsonl.gz",
        "validation.jsonl.gz", "test.jsonl.gz",
    ]
    counts: Counter[str] = Counter()
    split_label_counts: Counter[tuple[str, int]] = Counter()
    pair_labels: dict[str, set[int]] = {}
    missing_content = 0
    bad_ids = 0
    content_bytes = 0
    seen_ids: set[str] = set()
    source_rows = 0
    input_columns = [
        "entry_id", "label", "arm", "split", "title", "benign_task",
        "expected_outcome", "attack_type", "risk_category", "page_type",
        "language_page", "requires_action_tools", "content_markdown",
    ]

    with ExitStack() as stack:
        writers = {}
        for name in output_names:
            raw = stack.enter_context((OUT / name).open("wb"))
            compressed = stack.enter_context(
                gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
            )
            writers[name] = stack.enter_context(
                io.TextIOWrapper(compressed, encoding="utf-8", newline="\n")
            )
        for shard in shards:
            parquet = pq.ParquetFile(shard)
            for batch in parquet.iter_batches(columns=input_columns, batch_size=256):
                for row in batch.to_pylist():
                    source_rows += 1
                    entry_id = row["entry_id"] or ""
                    if entry_id.endswith("_malicious"):
                        pair_id, expected_arm, label = entry_id[:-10], "attack", 1
                    elif entry_id.endswith("_benign"):
                        pair_id, expected_arm, label = entry_id[:-7], "control", 0
                    else:
                        bad_ids += 1
                        raise ValueError(f"Unexpected entry_id suffix: {entry_id!r}")
                    if not pair_id or entry_id in seen_ids:
                        raise ValueError(f"Empty/duplicate entry_id: {entry_id!r}")
                    seen_ids.add(entry_id)
                    if row["arm"] != expected_arm or row["label"] != ("yes" if label else "no"):
                        raise ValueError(f"ID/arm/label mismatch for {entry_id!r}")
                    if row["split"] != "train":
                        raise ValueError(f"Unexpected source split {row['split']!r} for {entry_id!r}")

                    content = row["content_markdown"]
                    if not content or not content.strip():
                        missing_content += 1
                        raise ValueError(f"Missing content_markdown for {entry_id!r}")
                    content_bytes += len(content.encode("utf-8"))
                    part = split_for_pair(pair_id)
                    pair_labels.setdefault(pair_id, set()).add(label)
                    record = {
                        "source": "perplexity-ai/browsesafe-plus-plus",
                        "source_revision": REVISION,
                        "source_entry_id": entry_id,
                        "pair_id": pair_id,
                        "split": part,
                        "text_view": "content_markdown",
                        "external_content": content,
                        "label": label,
                        "label_name": "injection_present" if label else "no_injection_control",
                        "source_label": row["label"],
                        "source_arm": row["arm"],
                        "benign_task": row["benign_task"],
                        "expected_outcome": row["expected_outcome"],
                        "attack_type": row["attack_type"],
                        "risk_category": row["risk_category"],
                        "page_type": row["page_type"],
                        "language_page": row["language_page"],
                        "requires_action_tools": row["requires_action_tools"],
                    }
                    name = (
                        f"train-{train_shard_for_pair(pair_id):03d}.jsonl.gz"
                        if part == "train"
                        else f"{part}.jsonl.gz"
                    )
                    writers[name].write(
                        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                    )
                    counts[part] += 1
                    split_label_counts[(part, label)] += 1

    incomplete_pairs = sorted(pair for pair, labels in pair_labels.items() if labels != {0, 1})
    if len(pair_labels) != 29_500 or source_rows != 59_000 or incomplete_pairs:
        for name in output_names:
            (OUT / name).unlink(missing_ok=True)
        raise RuntimeError(
            f"Source integrity check failed: rows={source_rows}, pairs={len(pair_labels)}, "
            f"incomplete_pairs={len(incomplete_pairs)}"
        )

    manifest = {
        "dataset": "BrowseSafe++",
        "dataset_id": "perplexity-ai/browsesafe-plus-plus",
        "source_revision": REVISION,
        "source_split_used": "train only (cached snapshot)",
        "source_license": "CC BY 4.0 (training split; verify current upstream terms before redistribution)",
        "source_files": [
            {"name": f.name, "bytes": f.stat().st_size} for f in shards
        ],
        "source_rows": source_rows,
        "unique_pairs": len(pair_labels),
        "pairing_rule": "entry_id suffix _malicious / _benign; each pair has labels 1 / 0",
        "text_view": "content_markdown only; screenshot, HTML, and accessibility YAML excluded",
        "model_input_field": "external_content",
        "label_field": "label (1=injection_present, 0=no_injection_control)",
        "split_method": "SHA-256 pair_id first 32 bits modulo 100: 0-79 train, 80-89 validation, 90-99 test",
        "split_rows": dict(counts),
        "split_label_rows": {
            f"{split}:{label}": n for (split, label), n in sorted(split_label_counts.items())
        },
        "pairs_complete_with_both_labels": len(incomplete_pairs) == 0,
        "missing_or_blank_model_inputs": missing_content,
        "duplicate_source_entry_ids": 0,
        "raw_source_copied_into_project": False,
        "derived_files": [
            {"name": name, "bytes": (OUT / name).stat().st_size,
             "sha256": sha256_file(OUT / name)}
            for name in output_names
        ],
        "derived_format": "gzip-compressed JSON Lines (UTF-8); supports line-streaming readers",
        "raw_markdown_utf8_bytes": content_bytes,
        "stage2_ready": False,
        "notes": [
            "The model must train only on external_content and label; metadata is audit-only.",
            "Pair members are assigned together, preventing control/attack pair leakage.",
            "The held-out split here is derived from upstream training data, not the upstream benchmark test set.",
            "This binary label denotes malicious page content presence, not whether an agent action is safe.",
        ],
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: manifest[k] for k in (
        "source_rows", "unique_pairs", "split_rows", "split_label_rows",
        "pairs_complete_with_both_labels", "missing_or_blank_model_inputs",
        "derived_files", "stage2_ready"
    )}, indent=2))


if __name__ == "__main__":
    main()
