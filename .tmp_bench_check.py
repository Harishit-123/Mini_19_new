import requests
from pathlib import Path
token = (Path.home()/".cache/huggingface/token").read_text(encoding="utf-8").strip()
url = "https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus/resolve/main/test/data/test-0010.parquet"
out = Path(".tmp-bench/test-0010.parquet")
with requests.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=300) as r:
    r.raise_for_status()
    with out.open("wb") as f:
        for chunk in r.iter_content(1024*1024): f.write(chunk)
print("size", out.stat().st_size)
import pyarrow.parquet as pq
pf = pq.ParquetFile(out)
print("rows", pf.metadata.num_rows)
print("cols", pf.schema_arrow.names)
row = next(pf.iter_batches(batch_size=1, columns=["entry_id","content_markdown","content_html","content_ax_yaml"])).to_pylist()[0]
print("entry_id", row["entry_id"])
for k in ("content_markdown","content_html","content_ax_yaml"):
    v=row.get(k)
    print(k, type(v).__name__, (len(v) if isinstance(v,str) else None), (v[:120] if isinstance(v,str) else v))
