from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.data.loader import load_corpus, load_qrels, load_queries
from src.eval.badcase import classify_badcase, export_badcases
from src.eval.metrics import evaluate_rankings, summarize_latency
from src.pipeline import HybridRetrievalPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="运行混合检索离线评测并导出 Bad Case。")
    parser.add_argument("--config", default="configs/base.yaml", help="配置文件路径")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    eval_cfg = cfg["eval"]

    corpus = load_corpus(data_cfg["corpus_path"])
    queries = load_queries(data_cfg["queries_path"])
    qrels = load_qrels(data_cfg["qrels_path"])

    pipeline = HybridRetrievalPipeline(cfg).fit(corpus)

    bm25_preds: dict[str, list[str]] = {}
    dense_preds: dict[str, list[str]] = {}
    rrf_preds: dict[str, list[str]] = {}
    final_preds: dict[str, list[str]] = {}
    latencies_ms: list[float] = []
    badcases: list[dict[str, str]] = []
    badcase_top_k = int(eval_cfg.get("badcase_top_k", 5))

    for q in queries:
        qid = q["query_id"]
        qtext = q["text"]
        res = pipeline.search(qtext)

        bm25_ids = [d for d, _ in res.bm25]
        dense_ids = [d for d, _ in res.dense]
        rrf_ids = [d for d, _ in res.rrf]
        final_ids = [d for d, _ in res.final]

        bm25_preds[qid] = bm25_ids
        dense_preds[qid] = dense_ids
        rrf_preds[qid] = rrf_ids
        final_preds[qid] = final_ids
        latencies_ms.append(res.latency_ms)

        rel_ids = {d for d, rel in qrels.get(qid, {}).items() if rel > 0}
        if rel_ids:
            err_type = classify_badcase(
                relevant_ids=rel_ids,
                bm25_ids=bm25_ids,
                dense_ids=dense_ids,
                rrf_ids=rrf_ids,
                final_ids=final_ids,
                top_k=badcase_top_k,
            )
            if err_type is not None:
                badcases.append(
                    {
                        "query_id": qid,
                        "query": qtext,
                        "error_type": err_type,
                        "relevant_docs": ",".join(sorted(rel_ids)),
                        "final_top_docs": ",".join(final_ids[:badcase_top_k]),
                        "bm25_top3": ",".join(bm25_ids[:3]),
                        "dense_top3": ",".join(dense_ids[:3]),
                    }
                )

    ks = eval_cfg.get("ks", [3, 5, 10])
    report = {
        "bm25": evaluate_rankings(qrels, bm25_preds, ks=ks),
        "dense": evaluate_rankings(qrels, dense_preds, ks=ks),
        "rrf": evaluate_rankings(qrels, rrf_preds, ks=ks),
        "final": evaluate_rankings(qrels, final_preds, ks=ks),
        "latency": summarize_latency(latencies_ms),
        "badcase_count": len(badcases),
    }

    out_dir = Path(eval_cfg.get("output_dir", "reports"))
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    export_badcases(
        rows=badcases,
        csv_path=out_dir / "badcases.csv",
        md_path=out_dir / "badcases.md",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Reports written to {out_dir}/ (metrics.json, badcases.csv, badcases.md)")


if __name__ == "__main__":
    main()
