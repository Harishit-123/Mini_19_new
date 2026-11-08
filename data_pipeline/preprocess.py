"""Inspect downloaded schemas; deliberately does not guess label mappings."""
from datasets import load_from_disk
from pathlib import Path
import json

def main():
    out = Path("data/processed"); out.mkdir(parents=True, exist_ok=True)
    for name in ("spml", "deepset"):
        path = Path("data/raw") / name
        if not path.exists():
            print(f"Missing {path}; run python -m datasets.download_datasets"); continue
        ds = load_from_disk(str(path)); report = {}
        for split, part in ds.items():
            report[split] = {"rows": len(part), "columns": part.column_names, "sample": part.select(range(min(3, len(part)))).to_dict()}
        (out / f"{name}_schema_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(name, json.dumps(report, indent=2, default=str))

if __name__ == "__main__": main()
