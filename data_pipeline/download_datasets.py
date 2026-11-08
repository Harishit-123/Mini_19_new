"""Download fresh HF dataset snapshots and write a schema report."""
from datasets import load_dataset
from pathlib import Path
from datetime import datetime, timezone
import json

SOURCES = {"spml": "reshabhs/SPML_Chatbot_Prompt_Injection", "deepset": "deepset/prompt-injections"}

def main():
    raw, meta = Path("data/raw"), Path("data/metadata")
    raw.mkdir(parents=True, exist_ok=True); meta.mkdir(parents=True, exist_ok=True)
    report = {"downloaded_at_utc": datetime.now(timezone.utc).isoformat(), "datasets": {}}
    for key, repo in SOURCES.items():
        print(f"Loading {repo}")
        ds = load_dataset(repo)
        dest = raw / key
        ds.save_to_disk(str(dest))
        report["datasets"][key] = {"repository": repo, "saved_to": str(dest), "splits": {s: {"rows": len(d), "columns": d.column_names, "features": str(d.features)} for s, d in ds.items()}}
    (meta / "download_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__": main()
