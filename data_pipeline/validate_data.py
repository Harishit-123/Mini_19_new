import json
from collections import Counter
from pathlib import Path

def main():
    p = Path("data/synthetic/context_actions.jsonl")
    if not p.exists(): raise SystemExit("Generate data first.")
    counts, groups = Counter(), Counter(); errors = []
    label_names = {0: "ALLOW", 1: "REVIEW", 2: "BLOCK"}
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        r = json.loads(line); counts[r["label"]] += 1; groups[r["scenario_id"]] += 1
        if set(r["features"]) != {"I","G","S","T","C"}: errors.append(f"line {n}: feature keys")
        if r["label"] not in label_names: errors.append(f"line {n}: invalid label {r[\"label\"]!r}")
        if any(not 0 <= float(x) <= 1 for x in r["features"].values()): errors.append(f"line {n}: feature range")
    print({"rows": sum(counts.values()), "labels": {label_names[k]: v for k, v in sorted(counts.items())}, "templates": len(groups), "variations_per_template": sorted(set(groups.values()))})
    if errors: raise SystemExit("Validation errors: " + "; ".join(errors[:10]))
    print("Structural checks passed; semantic label quality still requires human review.")

if __name__ == "__main__": main()
