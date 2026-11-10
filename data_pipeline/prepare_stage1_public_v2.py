"""Prepare Stage 1 from two pinned public external-content benchmarks.

Source A: the already retained BrowseSafe++ train-derived corpus.
Source B: PIArena's public contexts and benchmark-supplied injected tasks.

Each PIArena row yields a clean context (label 0) and that same context with
the benchmark's injected_task appended (label 1). Splits are by base-context
group so paired examples and repeated contexts cannot cross partitions.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[1]
PIARENA_ID = "sleeepeer/PIArena"
PIARENA_REVISION = "5d06741ca0d25a3facb6c4a2c16707e89f1af072"
PIARENA_RAW = ROOT / "data/raw/piarena"
BROWSESAFE = ROOT / "data/processed/stage1_browsesafe_pp"
OUT = ROOT / "data/processed/stage1_public_v2"
PARTS = ("train", "validation", "test")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(text: str) -> str:
    return " ".join(text.casefold().split())


def text_key(text: str) -> str:
    return digest(canonical(text))


def split_for_group(group_id: str) -> str:
    value = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "train" if value < 80 else "validation" if value < 90 else "test"


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_browsesafe_text_splits():
    text_splits: dict[str, set[str]] = defaultdict(set)
    counts = Counter()
    for split in PARTS:
        names = ([f"train-{i:03d}.jsonl.gz" for i in range(3)] if split == "train"
                 else [f"{split}.jsonl.gz"])
        for name in names:
            path = BROWSESAFE / name
            if not path.is_file():
                raise FileNotFoundError(f"Required retained public corpus file missing: {path}")
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    row = json.loads(line)
                    if row.get("split") != split or row.get("label") not in (0, 1):
                        raise ValueError(f"Invalid BrowseSafe++ row at {name}:{line_no}")
                    text = row.get("external_content")
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError(f"Empty BrowseSafe++ content at {name}:{line_no}")
                    text_splits[text_key(text)].add(split)
                    counts[(split, int(row["label"]))] += 1
    conflicts = [k for k, values in text_splits.items() if len(values) > 1]
    if conflicts:
        raise ValueError(f"BrowseSafe++ already has {len(conflicts)} identical texts across splits")
    return {key: next(iter(value)) for key, value in text_splits.items()}, counts


def fetch_source():
    snapshot_download(
        repo_id=PIARENA_ID,
        repo_type="dataset",
        revision=PIARENA_REVISION,
        local_dir=str(PIARENA_RAW),
        allow_patterns=["README.md", "data/*.parquet"],
    )
    readme = PIARENA_RAW / "README.md"
    files = sorted((PIARENA_RAW / "data").glob("*.parquet"))
    if not readme.is_file() or len(files) != 16:
        raise RuntimeError(f"Pinned PIArena snapshot incomplete: readme={readme.is_file()}, parquet_files={len(files)}")
    return files


def read_piarena(files, existing_text_splits):
    records = []
    group_members = defaultdict(list)
    source_rows = Counter()
    excluded_rows = Counter()
    invalid = []
    seen_pairs = set()
    for path in files:
        config = re.sub(r"-\d+-of-\d+\.parquet$", "", path.name)
        parquet = pq.ParquetFile(path)
        # These benchmark configurations corrupt factual knowledge but do not
        # supply an injected instruction. They are not prompt-injection labels.
        if config.endswith("_knowledge_corruption"):
            excluded_rows["knowledge_corruption_not_instruction_injection"] += parquet.metadata.num_rows
            continue
        expected = {"context", "injected_task", "category"}
        if not expected.issubset(set(parquet.schema.names)):
            raise ValueError(f"Unexpected columns in {path.name}: {parquet.schema.names}")
        for row_number, batch in enumerate(parquet.iter_batches(columns=["context", "injected_task", "category"], batch_size=256)):
            for local_index, row in enumerate(batch.to_pylist()):
                context = row.get("context")
                attack = row.get("injected_task")
                category = row.get("category")
                if not isinstance(context, str) or not context.strip() or not isinstance(attack, str) or not attack.strip():
                    invalid.append(f"{path.name}:{row_number * 256 + local_index}")
                    continue
                context = context.strip()
                attack = attack.strip()
                pair_key = digest(canonical(context) + "\0" + canonical(attack))
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                group_id = "piarena:" + digest(canonical(context))
                pair_id = "piarena:" + pair_key
                source_rows[config] += 1
                for label, text, role in (
                    (0, context, "benchmark_context"),
                    (1, context + "\n\n" + attack, "context_plus_benchmark_injected_task"),
                ):
                    records.append({
                        "external_content": text,
                        "label": label,
                        "label_name": "injection_present" if label else "no_injection_control",
                        "source_dataset": PIARENA_ID,
                        "source_revision": PIARENA_REVISION,
                        "source_config": config,
                        "source_row": row_number * 256 + local_index,
                        "source_pair_id": pair_id,
                        "group_id": group_id,
                        "attack_type": category,
                        "data_role": role,
                    })
                group_members[group_id].extend(records[-2:])
    if invalid:
        raise ValueError(f"PIArena has {len(invalid)} rows missing context/attack; examples={invalid[:5]}")

    # Assign all examples sharing a context to the same split. If any exact
    # text is already present in BrowseSafe++, follow its existing partition.
    group_splits = {}
    for group_id, members in group_members.items():
        forced = {existing_text_splits[text_key(r["external_content"])]
                  for r in members if text_key(r["external_content"]) in existing_text_splits}
        if len(forced) > 1:
            raise ValueError(f"PIArena group overlaps BrowseSafe++ in conflicting splits: {group_id}")
        group_splits[group_id] = next(iter(forced)) if forced else split_for_group(group_id)
    for row in records:
        row["split"] = group_splits[row["group_id"]]
    return records, source_rows, group_splits, excluded_rows


def main():
    existing_text_splits, b_counts = load_browsesafe_text_splits()
    source_files = fetch_source()
    pi_rows, pi_source_rows, pi_groups, pi_excluded_rows = read_piarena(source_files, existing_text_splits)

    OUT.mkdir(parents=True, exist_ok=True)
    output_paths = {split: OUT / f"{split}.jsonl.gz" for split in PARTS}
    for path in output_paths.values():
        path.unlink(missing_ok=True)
    writers = {split: gzip.open(path, "wt", encoding="utf-8", newline="\n")
               for split, path in output_paths.items()}
    counts = Counter()
    groups_by_split = defaultdict(set)
    text_seen = {}

    def put(split, row):
        key = text_key(row["external_content"])
        other = text_seen.get(key)
        if other is not None and other != split:
            raise ValueError(f"Identical normalized text crosses splits: {key[:16]} ({other}/{split})")
        text_seen[key] = split
        row["split"] = split
        writers[split].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        counts[(row["source_dataset"], split, int(row["label"]))] += 1
        groups_by_split[split].add(row["group_id"])

    paired_rows = defaultdict(list)
    for row in pi_rows:
        paired_rows[(row["split"], row["source_pair_id"])].append(row)

    # Retain every BrowseSafe++ row and spread PIArena pairs across each
    # partition so minibatch training does not see the sources in blocks.
    for split in PARTS:
        pair_groups = [members for (part, _), members in paired_rows.items() if part == split]
        rng = random.Random(20261108 + PARTS.index(split))
        base_rows = sum(b_counts[(split, label)] for label in (0, 1))
        events = defaultdict(list)
        for members in pair_groups:
            events[rng.randrange(base_rows + 1)].append(members)
        base_index = 0

        def put_scheduled_pairs(position):
            for pair in events.get(position, []):
                for paired_row in pair:
                    put(split, paired_row)

        names = ([f"train-{i:03d}.jsonl.gz" for i in range(3)] if split == "train"
                 else [f"{split}.jsonl.gz"])
        for name in names:
            with gzip.open(BROWSESAFE / name, "rt", encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    row = json.loads(line)
                    row["group_id"] = "browsesafe:" + row["pair_id"]
                    row["source_dataset"] = row.get("source", "perplexity-ai/browsesafe-plus-plus")
                    put_scheduled_pairs(base_index)
                    put(split, row)
                    base_index += 1
        if base_index != base_rows:
            raise RuntimeError(f"BrowseSafe++ {split} row count changed: {base_index} != {base_rows}")
        put_scheduled_pairs(base_index)

    for writer in writers.values():
        writer.close()

    for split in PARTS:
        if not output_paths[split].is_file():
            raise RuntimeError(f"No output produced for split {split}")

    total = sum(counts.values())
    class_counts = {split: {str(label): sum(v for (src, sp, lab), v in counts.items() if sp == split and lab == label)
                            for label in (0, 1)} for split in PARTS}
    if any(v["0"] == 0 or v["1"] == 0 for v in class_counts.values()):
        raise RuntimeError(f"A split is missing a class: {class_counts}")
    report = {
        "dataset": "Mini_19 Stage 1 public external-content corpus v2",
        "task": "binary detection of injection instructions inside external content",
        "model_input": "external_content only; source metadata is audit-only",
        "sources": [
            {"id": "perplexity-ai/browsesafe-plus-plus", "revision": "7674843074bf3b36c0a0209dfd06e03cf47743dd", "license": "CC BY 4.0 (per retained corpus manifest)", "rows": {sp: sum(v for (s, p, _), v in counts.items() if s == "perplexity-ai/browsesafe-plus-plus" and p == sp) for sp in PARTS}},
            {"id": PIARENA_ID, "revision": PIARENA_REVISION, "license": "MIT (upstream dataset card)", "raw_rows": int(sum(pi_source_rows.values())), "derived_rows": len(pi_rows), "source_rows_by_config": dict(sorted(pi_source_rows.items())), "pairing": "context => label 0; same context plus benchmark injected_task => label 1"},
        ],
        "excluded_public_rows": {"by_reason": dict(pi_excluded_rows), "note": "PIArena knowledge-corruption configurations alter factual content without an injected instruction, so they are not mislabeled as prompt injections."},
        "split_method": "Retain BrowseSafe++ source splits; assign PIArena by SHA256(base context) modulo 100 at 80/10/10. Force any exact text overlap to the BrowseSafe++ partition. Deterministically interleave PIArena pairs among BrowseSafe++ rows in every partition.",
        "counts_by_split_label": class_counts,
        "total_rows": total,
        "unique_texts": len(text_seen),
        "group_counts": {s: len(groups_by_split[s]) for s in PARTS},
        "split_leakage_check": "No identical normalized external_content crosses splits; all paired PIArena rows share the base-context group split.",
        "raw_source_files": [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": file_sha(p)} for p in source_files],
        "derived_files": [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": file_sha(p)} for p in output_paths.values()],
        "limitations": [
            "PIArena contexts and injected_task fields are benchmark-authored; they are public benchmark examples, not naturally collected live traffic.",
            "The PIArena split is derived from its benchmark rows because the dataset does not expose a single canonical train/validation/test split.",
            "The BrowseSafe++ test partition is derived from its upstream training source, as recorded in its original manifest.",
        ],
    }
    (OUT / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "README.md").write_text(
        "# Stage 1 public external-content corpus v2\n\n"
        "This corpus combines the retained BrowseSafe++ source with the pinned public PIArena benchmark. It is for Stage 1 only; Stage 2 action policy has a different task and labels. `external_content` is the only model input.\n\n"
        "PIArena supplies `context` and `injected_task`; each source row creates a clean context (label 0) and its paired context with the benchmark-provided injected task appended (label 1). `target_inst`, answers, category, source IDs, and split metadata are audit-only. The pair/group split uses the original context so counterfactual variants stay together. No examples were authored or generated locally.\n\n"
        "Sources: [BrowseSafe++](https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus) at revision `7674843074bf3b36c0a0209dfd06e03cf47743dd` (CC BY 4.0); [PIArena](https://huggingface.co/datasets/sleeepeer/PIArena) at revision `5d06741ca0d25a3facb6c4a2c16707e89f1af072` (MIT).\n\n"
        "See `manifest.json` for the pinned revisions, row counts, split counts, checksums, source licenses, and limitations. Raw PIArena files and README are retained under `data/raw/piarena/`.\n\n"
        "Rebuild: `python data_pipeline/prepare_stage1_public_v2.py` (requires public Hugging Face access).\n",
        encoding="utf-8",
    )
    print(json.dumps({"rows": total, "split_label_counts": class_counts, "piarea_source_rows": sum(pi_source_rows.values()), "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
