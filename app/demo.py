from __future__ import annotations

import json
from pathlib import Path

import streamlit as st
import yaml

from src.data.loader import load_corpus
from src.pipeline import HybridRetrievalPipeline

st.set_page_config(page_title="RecSys / IR 混合检索 Demo", layout="wide")


@st.cache_resource
def load_pipeline(config_path: str = "configs/base.yaml") -> HybridRetrievalPipeline:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    corpus = load_corpus(cfg["data"]["corpus_path"])
    return HybridRetrievalPipeline(cfg).fit(corpus)


def render_hits(title: str, hits: list[tuple[str, float]], corpus: dict[str, dict]) -> None:
    st.subheader(title)
    if not hits:
        st.info("无命中结果")
        return
    for rank, (doc_id, score) in enumerate(hits, start=1):
        doc = corpus.get(doc_id, {})
        st.markdown(f"**#{rank} [{doc_id}] {doc.get('title', '')}**  (`score={score:.4f}`)")
        st.caption(doc.get("text", ""))


def main() -> None:
    st.title("RecSys / IR 混合检索 + 重排本地 Demo")
    st.caption("BM25 稀疏召回 + 稠密向量召回 + RRF 融合 + 可选 Cross-Encoder 重排")

    pipeline = load_pipeline()

    with st.sidebar:
        st.header("检索参数")
        top_k = st.slider("Top-K", min_value=1, max_value=10, value=5)
        bm25_w = st.slider("BM25 权重", min_value=0.0, max_value=2.0, value=1.0, step=0.1)
        dense_w = st.slider("Dense 权重", min_value=0.0, max_value=2.0, value=1.0, step=0.1)
        rrf_k = st.slider("RRF k", min_value=10, max_value=100, value=60, step=5)
        st.divider()
        st.write(f"Dense 后端：`{pipeline.dense.backend}`")
        st.write(f"重排状态：`{'开启' if pipeline.enable_rerank else '关闭'}`")

    query = st.text_input(
        "输入检索问题：",
        value="Windows Docker 挂载 HuggingFace 缓存很慢",
    )

    if query.strip():
        result = pipeline.search(
            query=query,
            top_k=top_k,
            bm25_weight=bm25_w,
            dense_weight=dense_w,
            rrf_k=rrf_k,
        )
        st.metric("本次端到端检索耗时 (ms)", f"{result.latency_ms:.2f}")

        col1, col2, col3 = st.columns(3)
        with col1:
            render_hits("BM25 召回", result.bm25[:top_k], pipeline.corpus)
        with col2:
            render_hits("Dense 召回", result.dense[:top_k], pipeline.corpus)
        with col3:
            render_hits("最终排序 (RRF / Rerank)", result.final[:top_k], pipeline.corpus)

    metrics_file = Path("reports/metrics.json")
    if metrics_file.exists():
        with st.expander("查看最近一次离线评测报告 (reports/metrics.json)"):
            st.json(json.loads(metrics_file.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
