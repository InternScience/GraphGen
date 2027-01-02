"""Unit tests for RocksDBKVStorage."""

from graphgen.storage.kv.rocksdb_storage import RocksDBKVStorage


def test_rocksdb_upsert_update_delete_and_empty_inputs(tmp_path):
    storage = RocksDBKVStorage(working_dir=str(tmp_path), namespace="test_kv")

    # Empty inputs are safe no-ops
    assert storage.upsert({}) == {}
    storage.update({})
    storage.delete([])

    # Upsert inserts only new keys and preserves existing values
    inserted = storage.upsert({"k1": {"a": 1, "b": 2}, "k2": {"a": 3, "b": 4}})
    assert set(inserted.keys()) == {"k1", "k2"}
    assert storage.get_by_id("k1") == {"a": 1, "b": 2}

    storage.update({"k1": {"a": 10, "b": 20}})
    reinserted = storage.upsert({"k1": {"a": 999}, "k3": {"a": 5, "b": 6}})
    assert reinserted == {"k3": {"a": 5, "b": 6}}
    assert storage.get_by_id("k1") == {"a": 10, "b": 20}
    assert storage.get_by_id("k3") == {"a": 5, "b": 6}

    # Delete removes existing keys, ignores missing/duplicate keys idempotently
    storage.delete(["k1", "k1", "nonexistent"])
    assert storage.get_by_id("k1") is None
    assert storage.get_by_id("k2") == {"a": 3, "b": 4}
    assert storage.get_by_id("k3") == {"a": 5, "b": 6}


def test_rocksdb_get_by_ids_projection_and_missing_keys(tmp_path):
    storage = RocksDBKVStorage(working_dir=str(tmp_path), namespace="test_kv_proj")
    storage.upsert(
        {
            "k1": {"name": "Alice", "type": "PERSON", "extra": "x"},
            "k2": {},
            "k3": {"name": "Bob", "type": "PERSON", "extra": "y"},
        }
    )

    # Without fields
    assert storage.get_by_ids(["k1", "missing", "k2"]) == [
        {"name": "Alice", "type": "PERSON", "extra": "x"},
        None,
        {},
    ]

    # With fields (including duplicate and absent field names)
    assert storage.get_by_ids(
        ["k1", "missing", "k2", "k3"],
        fields=["name", "type", "name", "absent_field"],
    ) == [
        {"name": "Alice", "type": "PERSON"},
        None,
        {},
        {"name": "Bob", "type": "PERSON"},
    ]

    # With empty fields list
    assert storage.get_by_ids(["k1", "missing", "k2"], fields=[]) == [
        {},
        None,
        {},
    ]


def test_rocksdb_large_batch_operations(tmp_path):
    storage = RocksDBKVStorage(working_dir=str(tmp_path), namespace="test_kv_batch")
    n = 1000
    batch_data = {f"item_{i}": {"val": i, "tag": f"t{i}"} for i in range(n)}

    left = storage.upsert(batch_data)
    assert len(left) == n
    assert len(storage.all_keys()) == n

    updated = {f"item_{i}": {"val": i * 2, "tag": "updated"} for i in range(n)}
    storage.update(updated)

    projected = storage.get_by_ids([f"item_{i}" for i in range(n)], fields=["val"])
    assert len(projected) == n
    assert projected[0] == {"val": 0}
    assert projected[-1] == {"val": (n - 1) * 2}

    storage.delete([f"item_{i}" for i in range(n)])
    assert storage.all_keys() == []
