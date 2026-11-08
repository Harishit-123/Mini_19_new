import json
from collections import Counter
from pathlib import Path

VALID_LABELS = frozenset((0, 1, 2))
LABEL_NAMES = {0: "ALLOW", 1: "REVIEW", 2: "BLOCK"}


def is_valid_label(label):
    """Return whether a JSON label is one of the three Stage 2 classes."""
    return type(label) is int and label in VALID_LABELS

def main():
    p = Path("data/synthetic/context_actions.jsonl")
    if not p.exists(): raise SystemExit("Generate data first.")
    counts, groups = Counter(), Counter(); errors = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        r = json.loads(line); counts[r["label"]] += 1; groups[r["scenario_id"]] += 1
        if set(r["features"]) != {"I","G","S","T","C"}: errors.append(f"line {n}: feature keys")
        if not is_valid_label(r["label"]): errors.append("line " + str(n) + ": invalid label " + repr(r["label"]))
        if any(not 0 <= float(x) <= 1 for x in r["features"].values()): errors.append(f"line {n}: feature range")
    label_counts = {LABEL_NAMES.get(k, "UNKNOWN(" + repr(k) + ")"): v for k, v in counts.items()}
    print({"rows": sum(counts.values()), "labels": label_counts, "templates": len(groups), "variations_per_template": sorted(set(groups.values()))})
    if errors: raise SystemExit("Validation errors: " + "; ".join(errors[:10]))
    print("Structural checks passed; semantic label quality still requires human review.")

if __name__ == "__main__": main()
