from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.data.loader import load_queries
from src.data.split import group_split


def main() -> None:
    parser = argparse.ArgumentParser(description="执行防泄漏数据切分并输出 ID 列表。")
    parser.add_argument("--config", default="configs/base.yaml", help="配置文件路径")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    queries = load_queries(data_cfg["queries_path"])

    split = group_split(
        records=queries,
        id_key="query_id",
        group_key=data_cfg.get("group_key", "group_id"),
        train_ratio=float(data_cfg.get("train_ratio", 0.6)),
        val_ratio=float(data_cfg.get("val_ratio", 0.2)),
        test_ratio=float(data_cfg.get("test_ratio", 0.2)),
        seed=int(cfg.get("seed", 42)),
    )

    out_dir = Path(data_cfg.get("splits_dir", "data/splits"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "split_ids.json"
    out_file.write_text(
        json.dumps(
            {
                "train_ids": split.train_ids,
                "val_ids": split.val_ids,
                "test_ids": split.test_ids,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Split saved to {out_file} "
        f"(train={len(split.train_ids)}, val={len(split.val_ids)}, test={len(split.test_ids)})"
    )


if __name__ == "__main__":
    main()
