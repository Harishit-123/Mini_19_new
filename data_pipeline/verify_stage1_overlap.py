
"""Check user-prompt overlap across Stage 1 dataset splits."""

from pathlib import Path
import json
import re

import pandas as pd


DATA = Path("data/processed/stage1")


def normalize(text):
    """Normalize text before comparing prompts."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def main():
    split_names = ["train", "validation", "test"]
    splits = {}

    # Load all three prepared splits.
    for name in split_names:
        path = DATA / f"{name}.csv"

        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run prepare_stage1 first."
            )

        df = pd.read_csv(path).fillna({"User Prompt": ""})
        df["user_norm"] = df["User Prompt"].map(normalize)
        splits[name] = df

    # Build normalized prompt sets.
    prompt_sets = {
        name: set(df["user_norm"])
        for name, df in splits.items()
    }

    # Check pairwise overlaps.
    pairwise_overlap = {}

    pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    for first, second in pairs:
        common = prompt_sets[first] & prompt_sets[second]

        pairwise_overlap[f"{first}_{second}"] = {
            "overlapping_unique_prompts": len(common),
            "examples": list(sorted(common))[:5],
        }

    # Check label conflicts for prompts appearing in multiple splits.
    prompt_locations = {}

    for split_name, df in splits.items():
        for _, row in df.iterrows():
            prompt = row["user_norm"]
            label = int(row["label"])

            if prompt not in prompt_locations:
                prompt_locations[prompt] = []

            prompt_locations[prompt].append({
                "split": split_name,
                "label": label,
            })

    cross_split_duplicates = {
        prompt: records
        for prompt, records in prompt_locations.items()
        if len({record["split"] for record in records}) > 1
    }

    conflicting_duplicates = {
        prompt: records
        for prompt, records in cross_split_duplicates.items()
        if len({record["label"] for record in records}) > 1
    }

    # Check duplicates within individual splits.
    within_split_duplicates = {}

    for name, df in splits.items():
        duplicate_count = int(
            df["user_norm"].duplicated(keep=False).sum()
        )

        within_split_duplicates[name] = duplicate_count

    report = {
        "normalization": "lowercase, trim and collapse whitespace",
        "unique_prompts_per_split": {
            name: len(prompt_sets[name])
            for name in split_names
        },
        "pairwise_overlap": pairwise_overlap,
        "total_cross_split_duplicate_prompts": len(
            cross_split_duplicates
        ),
        "cross_split_label_conflicts": len(
            conflicting_duplicates
        ),
        "within_split_duplicate_rows": within_split_duplicates,
        "cross_split_duplicate_examples": list(
            cross_split_duplicates.items()
        )[:5],
        "conflicting_duplicate_examples": list(
            conflicting_duplicates.items()
        )[:5],
    }

    output_path = DATA / "user_prompt_overlap_report.json"

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=2))
    print(f"\nReport saved to: {output_path.resolve()}")

    if cross_split_duplicates:
        print(
            "\nWARNING: User prompts overlap across dataset splits."
        )
    else:
        print(
            "\nSUCCESS: No normalized user-prompt overlap found."
        )


if __name__ == "__main__":
    main()
