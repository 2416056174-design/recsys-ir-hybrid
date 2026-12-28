from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_corpus(path: str | Path) -> dict[str, dict[str, Any]]:
    return {row["doc_id"]: row for row in read_jsonl(path)}


def load_queries(path: str | Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    for row in read_jsonl(path):
        qid = row["query_id"]
        did = row["doc_id"]
        rel = int(row.get("relevance", 1))
        qrels.setdefault(qid, {})[did] = rel
    return qrels
