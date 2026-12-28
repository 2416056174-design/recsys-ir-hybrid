from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SplitResult:
    train_ids: list[str]
    val_ids: list[str]
    test_ids: list[str]


def group_split(
    records: list[dict[str, Any]],
    id_key: str = "query_id",
    group_key: str = "group_id",
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> SplitResult:
    """按 group_key 分组切分，并强制断言 train/val/test 之间零组泄漏与零 ID 泄漏。"""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")

    group_to_ids: dict[str, list[str]] = {}
    for row in records:
        gid = str(row.get(group_key, row[id_key]))
        group_to_ids.setdefault(gid, []).append(str(row[id_key]))

    groups = sorted(group_to_ids.keys())
    rng = random.Random(seed)
    rng.shuffle(groups)

    n_groups = len(groups)
    n_train = max(1, int(round(n_groups * train_ratio))) if n_groups >= 3 else max(1, n_groups - 1)
    n_val = max(1, int(round(n_groups * val_ratio))) if n_groups >= 3 else 0
    if n_train + n_val >= n_groups and n_groups >= 3:
        n_val = 1
        n_train = n_groups - 2

    train_groups = set(groups[:n_train])
    val_groups = set(groups[n_train : n_train + n_val])
    test_groups = set(groups[n_train + n_val :])

    assert not (train_groups & val_groups), "Group leakage between train and val!"
    assert not (train_groups & test_groups), "Group leakage between train and test!"
    assert not (val_groups & test_groups), "Group leakage between val and test!"

    train_ids = [rid for g in sorted(train_groups) for rid in group_to_ids[g]]
    val_ids = [rid for g in sorted(val_groups) for rid in group_to_ids[g]]
    test_ids = [rid for g in sorted(test_groups) for rid in group_to_ids[g]]

    assert not (set(train_ids) & set(val_ids)), "ID leakage between train and val!"
    assert not (set(train_ids) & set(test_ids)), "ID leakage between train and test!"
    assert not (set(val_ids) & set(test_ids)), "ID leakage between val and test!"

    return SplitResult(train_ids=train_ids, val_ids=val_ids, test_ids=test_ids)
