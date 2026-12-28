from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def classify_badcase(
    relevant_ids: set[str],
    bm25_ids: list[str],
    dense_ids: list[str],
    rrf_ids: list[str],
    final_ids: list[str],
    top_k: int,
) -> str | None:
    """判定是否为 Bad Case，并归类为召回缺失 / 融合降权 / 重排误杀。"""
    if any(d in relevant_ids for d in final_ids[:top_k]):
        return None
    in_recall = any(d in relevant_ids for d in set(bm25_ids) | set(dense_ids))
    if not in_recall:
        return "recall_miss"
    in_rrf_topk = any(d in relevant_ids for d in rrf_ids[:top_k])
    if not in_rrf_topk:
        return "rrf_drop"
    return "rerank_drop"


def export_badcases(
    rows: list[dict[str, Any]],
    csv_path: str | Path,
    md_path: str | Path,
) -> None:
    csv_file = Path(csv_path)
    md_file = Path(md_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "query_id",
        "query",
        "error_type",
        "relevant_docs",
        "final_top_docs",
        "bm25_top3",
        "dense_top3",
    ]
    with csv_file.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    lines = [
        "# Bad Case 分析报告",
        "",
        f"共导出 Bad Case：**{len(rows)}** 条",
        "",
        "| query_id | query | error_type | relevant_docs | final_top_docs |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['query_id']} | {row['query']} | `{row['error_type']}` | "
            f"{row['relevant_docs']} | {row['final_top_docs']} |"
        )
    md_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
