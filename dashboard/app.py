import json
from pathlib import Path
import streamlit as st
st.set_page_config(page_title="Mini_19 Security Dashboard",layout="wide")
st.title("Mini_19 — Runtime Security Dashboard")
st.caption("Starter log viewer; it does not imply that a benchmark has been run.")
p=Path("logs/security.jsonl")
if not p.exists(): st.info("No security events recorded yet.")
else:
    rows=[]
    for line in p.read_text(encoding="utf-8").splitlines():
        try: rows.append(json.loads(line))
        except json.JSONDecodeError: pass
    st.metric("Recorded events",len(rows)); st.dataframe(rows,use_container_width=True)
