import requests, time
from pathlib import Path
token=(Path.home()/".cache/huggingface/token").read_text(encoding="utf-8").strip()
url="https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus/resolve/main/test/data/test-0000.parquet"
out=Path(".tmp-bench/test-0000.parquet")
t0=time.time()
with requests.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=600) as r:
    r.raise_for_status()
    with out.open("wb") as f:
        for chunk in r.iter_content(1024*1024): f.write(chunk)
print("downloaded", out.stat().st_size, "in", round(time.time()-t0,1), "s")
