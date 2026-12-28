from src.data.split import group_split


def test_group_split_has_no_leakage() -> None:
    records = [
        {"query_id": f"q{i}", "group_id": f"g{i // 2}"}
        for i in range(12)
    ]
    res = group_split(records, id_key="query_id", group_key="group_id", seed=42)

    train_set = set(res.train_ids)
    val_set = set(res.val_ids)
    test_set = set(res.test_ids)

    assert len(train_set) > 0
    assert len(val_set) > 0
    assert len(test_set) > 0
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert len(train_set | val_set | test_set) == len(records)

    id_to_group = {r["query_id"]: r["group_id"] for r in records}
    train_groups = {id_to_group[i] for i in train_set}
    val_groups = {id_to_group[i] for i in val_set}
    test_groups = {id_to_group[i] for i in test_set}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)
