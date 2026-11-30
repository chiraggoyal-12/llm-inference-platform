"""
Streamlit dashboard for the benchmark results.

    streamlit run dashboard.py

It reads one results/run_*.json file (pick it at the top of the page) and shows a summary table,
three bar charts, a latency-vs-concurrency line chart and the batching impact for HF FP32.
"""

import glob
import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

CONFIG_ORDER = ["hf_fp32", "hf_int8", "gguf_q8_0", "gguf_q4_k_m"]
# One fixed color per config, so a config looks the same in every chart.
CONFIG_COLORS = {
    "hf_fp32": "#2a78d6",
    "hf_int8": "#eb6834",
    "gguf_q8_0": "#1baf7a",
    "gguf_q4_k_m": "#eda100",
}

st.set_page_config(page_title="LLM Inference Benchmark", layout="wide")
st.title("LLM Inference Platform: benchmark results")

# ---- Pick a results file -------------------------------------------------------------
result_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json")), reverse=True)
# accuracy_*.json (from accuracy_eval.py) has a different layout; its numbers are in the README.
result_files = [path for path in result_files if not os.path.basename(path).startswith("accuracy_")]
if not result_files:
    st.warning("No results yet. Run `python run_all.py` first.")
    st.stop()

chosen_file = st.selectbox("Results file", result_files, format_func=os.path.basename)
with open(chosen_file, encoding="utf-8") as f:
    data = json.load(f)

# One row per (config, batching, concurrency). The per-request details are not needed here.
df = pd.DataFrame(data["results"]).drop(columns=["requests"])
# Known configs first, in a fixed order; any other config in the file (like vllm_fp16 from the
# Colab run) goes after them. Leaving it out of this list would turn its name into "nan".
config_order = CONFIG_ORDER + [name for name in df["config_name"].unique() if name not in CONFIG_ORDER]
machine = data["machine"]
st.caption(
    f"{machine['processor']} | {machine['physical_cores']} cores | {machine['total_ram_mb']} MB RAM | "
    f"{machine['threads_per_backend']} threads per backend | "
    f"{data['settings']['max_new_tokens']} new tokens per request | created {data['created_at']}"
)

# ---- Summary table and bar charts at one concurrency level ----------------------------
levels = sorted(df["concurrency_level"].unique())
concurrency = st.radio("Concurrency level for the table and bar charts", levels, horizontal=True)

# Batching off for every config, because llama.cpp has no batcher: this keeps the comparison fair.
# The batching effect has its own section at the bottom.
summary = df[(df["concurrency_level"] == concurrency) & (df["batching"] == "off")].copy()
summary["config_name"] = pd.Categorical(summary["config_name"], config_order, ordered=True)
summary = summary.sort_values("config_name")

st.subheader(f"Summary at concurrency {concurrency} (batching off)")
table = summary[[
    "config_name", "backend", "quantization", "throughput_tokens_per_sec",
    "p95_latency_ms", "peak_memory_mb", "avg_tokens_per_sec_per_request", "p50_ttft_ms",
]].rename(columns={
    "config_name": "config",
    "throughput_tokens_per_sec": "throughput (tok/s)",
    "p95_latency_ms": "P95 latency (ms)",
    "peak_memory_mb": "peak memory (MB)",
    "avg_tokens_per_sec_per_request": "tok/s per request",
    "p50_ttft_ms": "P50 time to first token (ms)",
})
st.dataframe(table.round(1), hide_index=True, width="stretch")


def bar_chart(column: str, title: str, axis_label: str):
    fig = px.bar(
        summary, x="config_name", y=column, color="config_name",
        color_discrete_map=CONFIG_COLORS, title=title,
        labels={"config_name": "config", column: axis_label},
    )
    fig.update_layout(showlegend=False)  # the x-axis already names each bar
    fig.update_traces(hovertemplate="%{x}: %{y:,.1f}<extra></extra>")
    return fig


left, middle, right = st.columns(3)
left.plotly_chart(bar_chart("throughput_tokens_per_sec", "Throughput (higher is better)",
                            "tokens / sec"), width="stretch")
middle.plotly_chart(bar_chart("p95_latency_ms", "P95 latency (lower is better)", "ms"),
                    width="stretch")
right.plotly_chart(bar_chart("peak_memory_mb", "Peak memory, RSS (lower is better)", "MB"),
                   width="stretch")

# ---- P95 latency vs concurrency ------------------------------------------------------
st.subheader("P95 latency vs concurrency (batching off)")
st.caption("Solid lines are the Transformers backend, dashed lines are llama.cpp.")
lines = df[df["batching"] == "off"].sort_values(["config_name", "concurrency_level"])
line_fig = px.line(
    lines, x="concurrency_level", y="p95_latency_ms", color="config_name",
    line_dash="backend", markers=True, color_discrete_map=CONFIG_COLORS,
    # Say which backend gets which line style; otherwise plotly picks by order of appearance.
    line_dash_map={"hf_transformers": "solid", "llama_cpp": "dash"},
    category_orders={"config_name": config_order},
    labels={"concurrency_level": "concurrent requests", "p95_latency_ms": "P95 latency (ms)",
            "config_name": "config"},
)
line_fig.update_xaxes(tickvals=levels)
st.plotly_chart(line_fig, width="stretch")

# ---- Batching impact ------------------------------------------------------------------
st.subheader("Batching impact: HF FP32 with vs without the request batcher")
fp32 = df[df["config_name"] == "hf_fp32"]
batch_levels = sorted(fp32[fp32["batching"] == "on"]["concurrency_level"].unique())
if not batch_levels or fp32[fp32["batching"] == "off"].empty:
    st.info("This results file has no HF FP32 run with both batching on and off.")
else:
    batch_concurrency = st.radio("Concurrency level", batch_levels,
                                 index=len(batch_levels) - 1, horizontal=True)
    off = fp32[(fp32["batching"] == "off") & (fp32["concurrency_level"] == batch_concurrency)].iloc[0]
    on = fp32[(fp32["batching"] == "on") & (fp32["concurrency_level"] == batch_concurrency)].iloc[0]
    change = (on["throughput_tokens_per_sec"] / off["throughput_tokens_per_sec"] - 1) * 100

    col_off, col_on = st.columns(2)
    col_off.metric("Throughput without batching", f"{off['throughput_tokens_per_sec']:.1f} tok/s")
    col_on.metric("Throughput with batching", f"{on['throughput_tokens_per_sec']:.1f} tok/s",
                  delta=f"{change:+.0f}%")
    col_off.metric("P95 latency without batching", f"{off['p95_latency_ms'] / 1000:.2f} s")
    col_on.metric("P95 latency with batching", f"{on['p95_latency_ms'] / 1000:.2f} s",
                  delta=f"{(on['p95_latency_ms'] / off['p95_latency_ms'] - 1) * 100:+.0f}%",
                  delta_color="inverse")
    st.caption(f"Average batch size with batching on: {on['avg_batch_size']:.1f} requests.")

with st.expander("All rows in this file"):
    st.dataframe(df.round(1), hide_index=True, width="stretch")
