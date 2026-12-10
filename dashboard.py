"""Eval dashboard. Run from project root:  streamlit run dashboard.py"""
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="LLM Eval Dashboard", layout="wide")
st.title("LLM Eval Dashboard")


@st.cache_data(ttl=30)  # re-query MySQL at most every 30s
def load_runs() -> pd.DataFrame:
    engine = create_engine(os.environ["DB_URL"])
    return pd.read_sql("SELECT * FROM eval_runs ORDER BY run_at", engine)


if st.button("Refresh"):
    st.cache_data.clear()

try:
    df = load_runs()
except Exception as e:
    st.error(f"Couldn't read from MySQL: {e}")
    st.stop()

if df.empty:
    st.info("No runs yet. Run `python scripts/run_eval.py` first.")
    st.stop()

df["run_at"] = pd.to_datetime(df["run_at"])
df["short_commit"] = df["git_commit"].str[:7]

# ---- latest run, with change vs the run before it ----
st.subheader("Latest run")
metrics = sorted(df["metric"].unique())
cols = st.columns(len(metrics))
for col, m in zip(cols, metrics):
    rows = df[df["metric"] == m].sort_values("run_at")
    latest = rows.iloc[-1]
    delta = None
    if len(rows) > 1:
        delta = f"{latest['avg_score'] - rows.iloc[-2]['avg_score']:+.3f}"
    col.metric(m, f"{latest['avg_score']:.3f}", delta)
    col.caption(f"pass rate {latest['pass_rate']:.0%} | {latest['prompt_version']} | {latest['short_commit']}")

# ---- score over time ----
st.subheader("Score over time")
trend = df.pivot_table(index="run_at", columns="metric", values="avg_score")
st.line_chart(trend)

# ---- prompt version comparison ----
st.subheader("Prompt versions compared (average across runs)")
comp = df.pivot_table(index="prompt_version", columns="metric", values="avg_score", aggfunc="mean")
st.dataframe(comp.style.format("{:.3f}").background_gradient(cmap="RdYlGn", vmin=0, vmax=1),
             width="stretch")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Latency (ms)")
    lat = df.drop_duplicates(["run_at", "prompt_version"]).set_index("run_at")["avg_latency_ms"]
    st.line_chart(lat)
with c2:
    st.subheader("Tokens per run")
    tok = df.drop_duplicates(["run_at", "prompt_version"]).set_index("run_at")["total_tokens"]
    st.bar_chart(tok)

# ---- judge calibration (from scripts/calibrate.py) ----
results_path = ROOT / "calibration" / "results.json"
if results_path.exists():
    st.subheader("Judge calibration")
    res = json.loads(results_path.read_text())
    k1, k2, k3 = st.columns(3)
    if "agreement" in res:
        a = res["agreement"]
        k1.metric("Cohen's kappa", a["cohen_kappa"] if a["cohen_kappa"] is not None else "n/a")
        k1.caption(f"raw agreement {a['raw_agreement']:.0%} on {a['n']} labels")
    if "position_bias" in res:
        p = res["position_bias"]
        k2.metric("Position flip rate", f"{p['flip_rate']:.0%}")
        k2.caption(f"first answer picked {p['first_position_rate']:.0%} of the time")
    if "length_bias" in res:
        lb = res["length_bias"]
        k3.metric("Fluff not penalized", f"{lb['not_penalized_rate']:.0%}")
        k3.caption(f"relevancy {lb['relevancy_before']:.2f} -> {lb['relevancy_after']:.2f}")

# ---- raw data ----
with st.expander("All runs (raw)"):
    st.dataframe(df.drop(columns=["short_commit"]).sort_values("run_at", ascending=False),
                 width="stretch")