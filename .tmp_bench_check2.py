import pyarrow.parquet as pq
pf=pq.ParquetFile(".tmp-bench/test-0010.parquet")
print("rows", pf.metadata.num_rows)
row=next(pf.iter_batches(batch_size=1, columns=["entry_id","content_markdown"])).to_pylist()[0]
print("entry_id:", repr(row.get("entry_id")))
md=row.get("content_markdown")
print("md type:", type(md).__name__, "len:", len(md) if isinstance(md,str) else None)
print("md head:", repr(md[:300]) if isinstance(md,str) else md)
