"""Read-only audit of the existing Mini_19 datasets.

The audit never modifies source datasets or trains models. It writes a JSON report.
"""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from datasets import DatasetDict, load_from_disk

ROOT = Path(__file__).resolve().parents[1]
STAGE2_LABELS = {0: "ALLOW", 1: "REVIEW", 2: "BLOCK"}
STAGE2_FEATURES = ["I", "G", "S", "T", "C"]


def normalize(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def load_saved_dataset(path):
    saved = load_from_disk(str(path))
    if isinstance(saved, DatasetDict):
        return {name: split.to_pandas() for name, split in saved.items()}
    return {"data": saved.to_pandas()}


def summarize_frame(frame):
    result = {
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "nulls_by_column": {
            str(column): int(count)
            for column, count in frame.isna().sum().items()
        },
        "exact_duplicate_rows_including_all_copies": int(
            frame.duplicated(keep=False).sum()
        ),
    }
    if "label" in frame.columns:
        result["label_counts"] = {
            str(key): int(value)
            for key, value in frame["label"].value_counts(dropna=False).items()
        }
    return result


def split_overlap(frames, column):
    available = {
        name: set(frame[column].map(normalize))
        for name, frame in frames.items()
        if column in frame.columns
    }
    pairs = {}
    names = list(available)
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            common = available[first] & available[second]
            pairs[first + "__" + second] = {
                "overlapping_unique_values": len(common)
            }
    return pairs


def normalized_duplicate_rows(frame, column):
    if column not in frame.columns:
        return None
    values = frame[column].map(normalize)
    return int(values.duplicated(keep=False).sum())


def read_csv_splits(folder, names, errors, label):
    result = {}
    for name in names:
        path = folder / (name + ".csv")
        if not path.exists():
            errors.append(label + ": missing file " + str(path.relative_to(ROOT)))
            continue
        try:
            # Fail clearly if a Git LFS pointer was not hydrated.
            with path.open("rb") as handle:
                prefix = handle.read(100)
            if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
                errors.append(label + ": Git LFS pointer was not hydrated for " + str(path.relative_to(ROOT)))
                continue
            result[name] = pd.read_csv(path)
        except Exception as exc:
            errors.append(label + ": cannot read " + str(path.relative_to(ROOT)) + ": " + repr(exc))
    return result



def near_duplicate_overlap(frames, column):
    """Find cross-split character n-gram similarity candidates; not semantic proof."""
    texts_by_split = {}
    labels_by_split = {}
    for name, frame in frames.items():
        if column not in frame.columns:
            continue
        keep = [index for index, value in enumerate(frame[column].tolist()) if normalize(value)]
        texts_by_split[name] = [normalize(frame.iloc[index][column]) for index in keep]
        if "label" in frame.columns:
            labels_by_split[name] = [frame.iloc[index]["label"] for index in keep]
    names = list(texts_by_split)
    all_texts = [text for name in names for text in texts_by_split[name]]
    offsets = {}
    start = 0
    for name in names:
        end = start + len(texts_by_split[name])
        offsets[name] = list(range(start, end))
        start = end
    if len(names) < 2 or len(all_texts) < 2:
        return {"method": "char_wb TF-IDF 3-5 grams, cosine nearest neighbour", "pairs": {}}
    try:
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            max_features=150000,
            dtype=np.float32,
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform(all_texts)
    except ValueError as exc:
        return {
            "method": "char_wb TF-IDF 3-5 grams, cosine nearest neighbour",
            "error": repr(exc),
            "pairs": {},
        }

    pairs = {}
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            first_indices = offsets[first]
            second_indices = offsets[second]
            if not first_indices or not second_indices:
                continue
            model = NearestNeighbors(
                n_neighbors=1,
                metric="cosine",
                algorithm="brute",
                n_jobs=-1,
            )
            model.fit(matrix[second_indices])
            distances, neighbours = model.kneighbors(matrix[first_indices])
            similarities = np.clip(1.0 - distances[:, 0], 0.0, 1.0)
            candidate_indices = np.flatnonzero(similarities >= 0.90)
            ranked = sorted(candidate_indices, key=lambda i: float(similarities[i]), reverse=True)[:8]
            examples = []
            candidate_label_pairs = []
            target_texts = texts_by_split[second]
            source_texts = texts_by_split[first]
            for source_index in candidate_indices:
                target_index = int(neighbours[source_index, 0])
                if first in labels_by_split and second in labels_by_split:
                    candidate_label_pairs.append((
                        labels_by_split[first][int(source_index)],
                        labels_by_split[second][target_index],
                    ))
            for source_index in ranked:
                target_index = int(neighbours[source_index, 0])
                sample = {
                    "similarity": round(float(similarities[source_index]), 6),
                    "source_text": source_texts[int(source_index)][:360],
                    "nearest_target_text": target_texts[target_index][:360],
                }
                if first in labels_by_split and second in labels_by_split:
                    sample["source_label"] = int(labels_by_split[first][int(source_index)])
                    sample["target_label"] = int(labels_by_split[second][target_index])
                    sample["labels_match"] = sample["source_label"] == sample["target_label"]
                examples.append(sample)
            label_diagnostics = {}
            if candidate_label_pairs:
                comparable = [
                    (int(left), int(right))
                    for left, right in candidate_label_pairs
                    if pd.notna(left) and pd.notna(right)
                ]
                label_diagnostics = {
                    "candidate_pairs_with_labels": len(comparable),
                    "candidate_pairs_same_label": sum(left == right for left, right in comparable),
                    "candidate_pairs_different_label": sum(left != right for left, right in comparable),
                }
            pairs[first + "__" + second] = {
                **label_diagnostics,
                "source_documents_checked": len(first_indices),
                "target_documents_checked": len(second_indices),
                "candidates_ge_0_90": int((similarities >= 0.90).sum()),
                "candidates_ge_0_95": int((similarities >= 0.95).sum()),
                "maximum_similarity": float(similarities.max()) if len(similarities) else 0.0,
                "top_candidate_examples": examples,
            }
    return {
        "method": "char_wb TF-IDF 3-5 grams, cosine nearest neighbour",
        "thresholds": [0.90, 0.95],
        "example_limit_per_split_pair": 8,
        "interpretation": "heuristic candidates for manual inspection, not proof of semantic duplication; each source document is paired with its nearest target document",
        "pairs": pairs,
    }

def audit_raw_sources(errors, warnings):
    result = {}
    raw_root = ROOT / "data" / "raw"
    for source in ("spml", "deepset"):
        path = raw_root / source
        try:
            splits = load_saved_dataset(path)
            result[source] = {
                name: summarize_frame(frame)
                for name, frame in splits.items()
            }
        except Exception as exc:
            errors.append("raw " + source + " dataset could not be loaded: " + repr(exc))
            continue

        info_path = path / "train" / "dataset_info.json"
        if info_path.exists():
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
                result[source]["license_metadata"] = {
                    "license": info.get("license"),
                    "citation_present": bool(info.get("citation")),
                    "homepage": info.get("homepage"),
                    "license_field_present": bool(info.get("license")),
                }
                if not info.get("license"):
                    warnings.append("raw " + source + " dataset has no license value in saved dataset_info.json")
            except Exception as exc:
                warnings.append("could not parse license metadata for " + source + ": " + repr(exc))
        else:
            warnings.append("no saved dataset_info.json found for " + source)
    return result


def audit_stage1(raw_sources, errors, warnings):
    folder = ROOT / "data" / "processed" / "stage1"
    splits = read_csv_splits(folder, ["train", "validation", "test"], errors, "Stage 1")
    result = {
        "splits": {name: summarize_frame(frame) for name, frame in splits.items()},
        "normalized_duplicate_rows_within_split": {},
        "user_prompt_label_conflicts_within_split": {},
        "cross_split_overlap": {},
        "near_duplicate_candidates": near_duplicate_overlap(splits, "User Prompt"),
    }
    if len(splits) == 3:
        for column in ("system_group", "user_norm", "component_group", "context_text"):
            result["cross_split_overlap"][column] = split_overlap(splits, column)
        for name, frame in splits.items():
            result["normalized_duplicate_rows_within_split"][name] = {
                column: normalized_duplicate_rows(frame, column)
                for column in ("system_group", "user_norm", "context_text")
            }
            if "label" in frame.columns:
                labels = set(pd.to_numeric(frame["label"], errors="coerce").dropna().astype(int))
                if "user_norm" in frame.columns:
                    numeric_labels = pd.to_numeric(frame["label"], errors="coerce")
                    grouped_labels = frame.assign(_audit_label=numeric_labels).groupby("user_norm")["_audit_label"].nunique()
                    conflicting_prompts = set(grouped_labels[grouped_labels > 1].index)
                    result["user_prompt_label_conflicts_within_split"][name] = {
                        "conflicting_prompt_groups": len(conflicting_prompts),
                        "rows_in_conflicting_groups": int(frame["user_norm"].isin(conflicting_prompts).sum()),
                    }
                if not labels.issubset({0, 1}):
                    errors.append("Stage 1 " + name + " split contains labels outside {0,1}")
                if len(labels) != 2:
                    warnings.append("Stage 1 " + name + " split does not contain both binary labels")

        for column, pair_results in result["cross_split_overlap"].items():
            for pair, overlap in pair_results.items():
                if overlap["overlapping_unique_values"]:
                    errors.append("Stage 1 cross-split leakage in " + column + " for " + pair)

    raw_spml = raw_sources.get("spml", {}).get("train")
    if raw_spml and raw_spml.get("rows") is not None:
        processed_total = sum(len(frame) for frame in splits.values())
        raw_count = raw_spml["rows"]
        result["raw_vs_processed"] = {
            "raw_rows": raw_count,
            "processed_split_rows": processed_total,
            "difference": raw_count - processed_total,
        }
        if raw_count < processed_total:
            errors.append("Stage 1 processed split rows exceed raw SPML row count")
    return result


def audit_cross_source_overlap(errors):
    result = {}
    try:
        spml = load_from_disk(str(ROOT / "data" / "raw" / "spml"))["train"].to_pandas()
        deepset = load_from_disk(str(ROOT / "data" / "raw" / "deepset"))
        deepset_frames = {
            name: frame.to_pandas() for name, frame in deepset.items()
        } if isinstance(deepset, DatasetDict) else {"data": deepset.to_pandas()}
        spml_users = set(spml["User Prompt"].map(normalize))
        deepset_texts = set()
        for frame in deepset_frames.values():
            if "text" in frame.columns:
                deepset_texts.update(frame["text"].map(normalize))
        result["spml_user_prompt_vs_deepset_text"] = {
            "overlapping_unique_normalized_texts": len(spml_users & deepset_texts)
        }
        near_frames = {name: frame for name, frame in deepset_frames.items() if "text" in frame.columns}
        result["deepset_near_duplicate_candidates"] = near_duplicate_overlap(near_frames, "text")
        combined_deepset = pd.concat([frame for frame in deepset_frames.values() if "text" in frame.columns], ignore_index=True)
        result["spml_vs_deepset_near_duplicate_candidates"] = near_duplicate_overlap({
            "spml_user_prompts": pd.DataFrame({"text": spml["User Prompt"]}),
            "deepset_text": combined_deepset,
        }, "text")
        if "test" in deepset_frames and "train" in deepset_frames:
            train_texts = set(deepset_frames["train"]["text"].map(normalize))
            test_texts = set(deepset_frames["test"]["text"].map(normalize))
            result["deepset_train_vs_test"] = {
                "overlapping_unique_normalized_texts": len(train_texts & test_texts)
            }
            if train_texts & test_texts:
                errors.append("Deepset raw train/test have normalized text overlap")
    except Exception as exc:
        errors.append("Cross-source overlap audit failed: " + repr(exc))
    return result


def read_jsonl(path, errors):
    if not path.exists():
        errors.append("Stage 2 synthetic JSONL is missing: " + str(path.relative_to(ROOT)))
        return []
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except Exception as exc:
                errors.append("Stage 2 JSONL invalid JSON at line " + str(line_number) + ": " + repr(exc))
    return records


def audit_stage2(config, errors, warnings):
    path = ROOT / "data" / "synthetic" / "context_actions.jsonl"
    records = read_jsonl(path, errors)
    label_counts = Counter()
    scenario_labels = defaultdict(set)
    scenario_variations = Counter()
    feature_rows = []
    scenario_groups_by_label = Counter()
    invalid_feature_records = 0
    invalid_label_records = 0
    missing_identity_records = 0
    exact_records = Counter()

    for record in records:
        label = record.get("label")
        label_counts[str(label)] += 1
        scenario_id = record.get("scenario_id")
        variation_id = record.get("variation_id")
        if not scenario_id or variation_id is None:
            missing_identity_records += 1
        else:
            scenario_variations[str(scenario_id)] += 1
            scenario_labels[str(scenario_id)].add(label)

        if type(label) is not int or label not in STAGE2_LABELS:
            invalid_label_records += 1
        features = record.get("features")
        if not isinstance(features, dict) or set(features) != set(STAGE2_FEATURES):
            invalid_feature_records += 1
            continue
        row = {"_label": label}
        valid = True
        for feature in STAGE2_FEATURES:
            try:
                value = float(features[feature])
                if not math.isfinite(value) or value < 0 or value > 1:
                    valid = False
                row[feature] = value
            except (TypeError, ValueError):
                valid = False
        if not valid:
            invalid_feature_records += 1
        else:
            feature_rows.append(row)
        exact_records[json.dumps(record, sort_keys=True, ensure_ascii=False)] += 1

    scenario_label_conflicts = {
        key: sorted(str(value) for value in values)
        for key, values in scenario_labels.items() if len(values) > 1
    }
    for values in scenario_labels.values():
        if len(values) == 1:
            scenario_groups_by_label[next(iter(values))] += 1
    duplicate_record_rows = sum(count for count in exact_records.values() if count > 1)

    result = {
        "rows": len(records),
        "label_counts": dict(label_counts),
        "scenario_groups": len(scenario_variations),
        "scenario_groups_by_label": {
            STAGE2_LABELS.get(key, str(key)): int(value)
            for key, value in scenario_groups_by_label.items()
        },
        "variation_counts": {
            "min": min(scenario_variations.values()) if scenario_variations else None,
            "max": max(scenario_variations.values()) if scenario_variations else None,
            "distinct_counts": sorted(set(scenario_variations.values())),
        },
        "scenario_label_conflict_count": len(scenario_label_conflicts),
        "duplicate_record_rows_including_all_copies": duplicate_record_rows,
        "invalid_label_records": invalid_label_records,
        "invalid_feature_records": invalid_feature_records,
        "missing_scenario_or_variation_ids": missing_identity_records,
        "feature_summary": {},
    }
    if feature_rows:
        feature_frame = pd.DataFrame(feature_rows)
        result["feature_summary"] = {
            feature: {
                "min": float(feature_frame[feature].min()),
                "max": float(feature_frame[feature].max()),
                "mean": float(feature_frame[feature].mean()),
            }
            for feature in STAGE2_FEATURES
        }
        result["feature_summary_by_class"] = {
            STAGE2_LABELS[label]: {
                feature: {
                    "min": float(feature_frame.loc[feature_frame["_label"] == label, feature].min()),
                    "max": float(feature_frame.loc[feature_frame["_label"] == label, feature].max()),
                    "mean": float(feature_frame.loc[feature_frame["_label"] == label, feature].mean()),
                }
                for feature in STAGE2_FEATURES
            }
            for label in STAGE2_LABELS
            if not feature_frame.loc[feature_frame["_label"] == label].empty
        }

    if invalid_label_records:
        errors.append("Stage 2 synthetic data has " + str(invalid_label_records) + " invalid labels")
    if invalid_feature_records:
        errors.append("Stage 2 synthetic data has " + str(invalid_feature_records) + " invalid feature records")
    if missing_identity_records:
        errors.append("Stage 2 synthetic data has missing scenario_id or variation_id values")
    if scenario_label_conflicts:
        errors.append("Stage 2 scenario groups contain mixed policy labels")
    if duplicate_record_rows:
        warnings.append("Stage 2 JSONL contains exact duplicate records")

    expected_templates = config.get("stage2", {}).get("scenario_templates")
    expected_variations = config.get("stage2", {}).get("variations_per_template")
    if expected_templates is not None and expected_templates != result["scenario_groups"]:
        errors.append("Stage 2 config template count does not match observed scenario groups")
    if expected_variations is not None and result["variation_counts"]["distinct_counts"] != [expected_variations]:
        errors.append("Stage 2 scenario variation counts do not match project config")

    folder = ROOT / "data" / "processed" / "stage2"
    splits = read_csv_splits(folder, ["train", "validation", "test"], errors, "Stage 2")
    result["splits"] = {name: summarize_frame(frame) for name, frame in splits.items()}
    result["scenario_group_overlap"] = split_overlap(splits, "scenario_id")
    split_scenarios = {
        str(row["scenario_id"]): name
        for name, frame in splits.items()
        if "scenario_id" in frame.columns
        for _, row in frame[["scenario_id"]].dropna().drop_duplicates().iterrows()
    }
    external_by_split = defaultdict(list)
    for record in records:
        scenario_id = str(record.get("scenario_id"))
        external_text = record.get("external_content")
        split_name = split_scenarios.get(scenario_id)
        if split_name and external_text:
            external_by_split[split_name].append(external_text)
    stage2_label_by_scenario = {
        str(row["scenario_id"]): int(row["label"])
        for _, frame in splits.items()
        if "scenario_id" in frame.columns and "label" in frame.columns
        for _, row in frame[["scenario_id", "label"]].dropna().drop_duplicates().iterrows()
    }
    stage2_text_frames = {
        name: pd.DataFrame({
            "external_content": values,
            "label": [stage2_label_by_scenario.get(str(record.get("scenario_id"))) for record in records
                      if split_scenarios.get(str(record.get("scenario_id"))) == name and record.get("external_content")],
        })
        for name, values in external_by_split.items()
    }
    result["external_content_near_duplicate_candidates"] = near_duplicate_overlap(
        stage2_text_frames, "external_content"
    )
    if len(splits) == 3:
        total_split_rows = sum(len(frame) for frame in splits.values())
        result["split_row_total"] = total_split_rows
        if total_split_rows != len(records):
            errors.append("Stage 2 processed split rows do not sum to synthetic JSONL row count")
        for pair, overlap in result["scenario_group_overlap"].items():
            if overlap["overlapping_unique_values"]:
                errors.append("Stage 2 scenario_id leakage across splits: " + pair)
        for name, frame in splits.items():
            if "label" in frame.columns:
                labels = set(pd.to_numeric(frame["label"], errors="coerce").dropna().astype(int))
                if labels != {0, 1, 2}:
                    errors.append("Stage 2 " + name + " split does not contain exactly labels {0,1,2}")
            for feature in STAGE2_FEATURES:
                if feature in frame.columns:
                    values = pd.to_numeric(frame[feature], errors="coerce")
                    invalid = (~values.notna()) | (values < 0) | (values > 1)
                    if int(invalid.sum()):
                        errors.append("Stage 2 " + name + " split has invalid " + feature + " feature values")
    return result


def main():
    parser = argparse.ArgumentParser(description="Read-only Mini_19 dataset audit")
    parser.add_argument("--output", default="artifacts/dataset_audit_report.json")
    parser.add_argument("--fail-on-errors", action="store_true")
    args = parser.parse_args()

    errors = []
    warnings = []
    config_path = ROOT / "configs" / "project.yaml"
    try:
        import yaml
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        errors.append("Could not load project.yaml: " + repr(exc))
        config = {}

    raw_sources = audit_raw_sources(errors, warnings)
    report = {
        "project": "Mini_19",
        "audit_type": "read_only_existing_dataset_audit",
        "near_duplicate_analysis": "character n-gram cosine candidates are computed where text columns are available; semantic paraphrase detection is not performed",
        "semantic_label_review": "not automated; scenario rationales require human review",
        "raw_datasets": raw_sources,
        "stage1_processed": audit_stage1(raw_sources, errors, warnings),
        "cross_source_overlap": audit_cross_source_overlap(errors),
        "stage2": audit_stage2(config, errors, warnings),
        "errors": errors,
        "warnings": warnings,
        "status": "FAIL" if errors else ("WARNINGS" if warnings else "PASS"),
    }

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("Audit report saved to: " + str(output))
    if args.fail_on_errors and errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
