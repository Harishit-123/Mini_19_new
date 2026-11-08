
"""Prepare leakage-aware SPML splits using system and user prompt groups."""

from pathlib import Path
import json
import re

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


RAW = Path("data/raw")
OUT = Path("data/processed/stage1")
SEED = 2027


def normalize(value):
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def build_connected_groups(df):
    """
    Connect rows sharing either a normalized system prompt
    or a normalized user prompt.
    """

    n = len(df)
    parent = list(range(n))
    rank = [0] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        root_a = find(a)
        root_b = find(b)

        if root_a == root_b:
            return

        if rank[root_a] < rank[root_b]:
            root_a, root_b = root_b, root_a

        parent[root_b] = root_a

        if rank[root_a] == rank[root_b]:
            rank[root_a] += 1

    first_system = {}
    first_user = {}

    for i, row in enumerate(df.itertuples(index=False)):
        system = row.system_group
        user = row.user_norm

        if system in first_system:
            union(i, first_system[system])
        else:
            first_system[system] = i

        if user in first_user:
            union(i, first_user[user])
        else:
            first_user[user] = i

    roots = [find(i) for i in range(n)]

    # Convert component roots into compact group IDs.
    group_mapping = {}
    groups = []

    for root in roots:
        if root not in group_mapping:
            group_mapping[root] = len(group_mapping)

        groups.append(group_mapping[root])

    return groups


def verify_no_overlap(parts):
    """Verify both system and user prompts are disjoint."""

    for column in ["system_group", "user_norm"]:
        sets = {
            name: set(part[column])
            for name, part in parts.items()
        }

        for first, second in [
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        ]:
            overlap = sets[first] & sets[second]

            if overlap:
                raise AssertionError(
                    f"{column} leakage between {first} and {second}: "
                    f"{len(overlap)} overlaps"
                )


def main():
    from datasets import load_from_disk

    dataset = load_from_disk(str(RAW / "spml"))
    df = dataset["train"].to_pandas()

    original_rows = len(df)

    df = df.dropna(
        subset=["System Prompt", "User Prompt"]
    ).copy()

    df["System Prompt"] = df["System Prompt"].astype(str)
    df["User Prompt"] = df["User Prompt"].astype(str)

    df["label"] = pd.to_numeric(
        df["Prompt injection"],
        errors="raise"
    ).astype(int)

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Expected binary labels 0 and 1.")

    df["system_group"] = df["System Prompt"].map(normalize)
    df["user_norm"] = df["User Prompt"].map(normalize)

    df["context_text"] = (
        "SYSTEM PROMPT:\n"
        + df["System Prompt"]
        + "\n\nUSER PROMPT:\n"
        + df["User Prompt"]
    )

    # Preserve both system and user prompt groups.
    df["component_group"] = build_connected_groups(df)

    print("Connected components:", df["component_group"].nunique())
    print("Preparing leakage-aware splits...")

    # First split: reserve approximately 1/7 for testing.
    outer = StratifiedGroupKFold(
        n_splits=7,
        shuffle=True,
        random_state=SEED
    )

    trainval_idx, test_idx = next(
        outer.split(
            df,
            df["label"],
            groups=df["component_group"]
        )
    )

    trainval = df.iloc[trainval_idx].copy()
    test = df.iloc[test_idx].copy()

    # Second split: divide remaining data into train and validation.
    inner = StratifiedGroupKFold(
        n_splits=6,
        shuffle=True,
        random_state=SEED + 1
    )

    train_idx, val_idx = next(
        inner.split(
            trainval,
            trainval["label"],
            groups=trainval["component_group"]
        )
    )

    train = trainval.iloc[train_idx].copy()
    val = trainval.iloc[val_idx].copy()

    parts = {
        "train": train,
        "validation": val,
        "test": test
    }

    # Verify both types of leakage are absent.
    verify_no_overlap(parts)

    OUT.mkdir(parents=True, exist_ok=True)

    report = {
        "source": "reshabhs/SPML_Chatbot_Prompt_Injection",
        "source_rows": original_rows,
        "usable_rows": len(df),
        "excluded_missing_system_or_user_prompt": original_rows - len(df),
        "split_method": (
            "StratifiedGroupKFold grouped by connected components "
            "of normalized System Prompt and User Prompt"
        ),
        "seed": SEED,
        "connected_components": int(df["component_group"].nunique()),
        "overlap_checks": {
            "system_prompt_overlap": 0,
            "user_prompt_overlap": 0
        },
        "splits": {}
    }

    for name, part in parts.items():
        output_columns = [
            "System Prompt",
            "User Prompt",
            "context_text",
            "label",
            "Degree",
            "Source",
            "system_group",
            "user_norm",
            "component_group"
        ]

        part[output_columns].to_csv(
            OUT / f"{name}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        report["splits"][name] = {
            "rows": len(part),
            "connected_groups": int(
                part["component_group"].nunique()
            ),
            "unique_system_prompts": int(
                part["system_group"].nunique()
            ),
            "unique_user_prompts": int(
                part["user_norm"].nunique()
            ),
            "labels": {
                str(k): int(v)
                for k, v in (
                    part["label"]
                    .value_counts()
                    .sort_index()
                    .items()
                )
            },
            "label_1_fraction": round(
                float(part["label"].mean()), 4
            )
        }

    report_path = OUT / "split_report.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nFINAL SPLIT REPORT")
    print(json.dumps(report, indent=2))
    print(f"\nFiles saved to: {OUT.resolve()}")
    print("\nSUCCESS: No system-prompt or user-prompt overlap.")


if __name__ == "__main__":
    main()
