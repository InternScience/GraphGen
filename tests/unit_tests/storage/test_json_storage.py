import json
import os

import pytest

from graphgen.storage.kv.json_storage import JsonKVStorage
from graphgen.utils import format as fmt


def test_json_kv_crud_and_reload(tmp_path):
    kv = JsonKVStorage(working_dir=str(tmp_path), namespace="chunks")
    assert kv.all_keys() == []

    inserted = kv.upsert({"a": {"x": 1, "y": 2}, "b": {"x": 3, "y": 4}})
    assert inserted == {"a": {"x": 1, "y": 2}, "b": {"x": 3, "y": 4}}
    # Existing keys are not overwritten by upsert
    assert kv.upsert({"a": {"x": 99}, "c": {"x": 5}}) == {"c": {"x": 5}}
    assert kv.get_by_id("a") == {"x": 1, "y": 2}
    assert kv.upsert({}) == {}

    kv.update({"a": {"x": 10, "y": 20}})
    assert kv.get_by_id("a") == {"x": 10, "y": 20}
    assert kv.filter_keys(["a", "b", "missing"]) == {"missing"}

    kv.index_done_callback()
    reloaded = JsonKVStorage(working_dir=str(tmp_path), namespace="chunks")
    assert reloaded.get_all() == {
        "a": {"x": 10, "y": 20},
        "b": {"x": 3, "y": 4},
        "c": {"x": 5},
    }

    reloaded.delete(["a", "nonexistent"])
    assert reloaded.get_by_id("a") is None
    assert set(reloaded.all_keys()) == {"b", "c"}
    reloaded.drop()
    assert reloaded.all_keys() == []


def test_get_by_ids_projection_edge_cases(tmp_path):
    kv = JsonKVStorage(working_dir=str(tmp_path), namespace="proj")
    kv.upsert(
        {
            "full": {"a": 1, "b": 2, "c": 3, "d": 4},
            "partial": {"a": 10, "extra": 99},
            "empty": {},
        }
    )
    ids = ["full", "partial", "empty", "missing"]

    assert kv.get_by_ids(ids) == [
        {"a": 1, "b": 2, "c": 3, "d": 4},
        {"a": 10, "extra": 99},
        {},
        None,
    ]
    # Single field hit and partial miss
    assert kv.get_by_ids(ids, fields=["a"]) == [{"a": 1}, {"a": 10}, {}, None]
    assert kv.get_by_ids(ids, fields=["b"]) == [{"b": 2}, {}, {}, None]
    # Multi field hit and partial miss
    assert kv.get_by_ids(ids, fields=["a", "c"]) == [
        {"a": 1, "c": 3},
        {"a": 10},
        {},
        None,
    ]
    assert kv.get_by_ids(ids, fields=["c", "d"]) == [
        {"c": 3, "d": 4},
        {},
        {},
        None,
    ]
    # Duplicate field names preserve order and deduplicate
    assert kv.get_by_ids(["full"], fields=["c", "a", "c"]) == [{"c": 3, "a": 1}]
    # Empty fields returns {} for existing keys (including empty dict) and None for missing
    assert kv.get_by_ids(ids, fields=[]) == [{}, {}, {}, None]
    # Generator input for ids works even when fallback triggers
    assert kv.get_by_ids((i for i in ids), fields=["b", "d"]) == [
        {"b": 2, "d": 4},
        {},
        {},
        None,
    ]


def test_write_json_atomic_preserves_existing_file_on_failure(tmp_path, monkeypatch):
    target = tmp_path / "state.json"
    fmt.write_json({"version": 1, "items": ["ok"]}, str(target))
    original_bytes = target.read_bytes()

    def _boom(_src, _dst):
        raise OSError("simulated crash during replace")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="simulated crash"):
        fmt.write_json({"version": 2, "items": ["broken"]}, str(target))

    # Original file is untouched and no temporary files remain in the directory
    assert target.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [target]


def test_write_json_bare_filename_in_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fmt.write_json({"hello": "世界"}, "bare.json")
    assert fmt.load_json("bare.json") == {"hello": "世界"}


def test_write_and_load_json_stdlib_fallback_and_special_types(tmp_path, monkeypatch):
    target = tmp_path / "special.json"
    # Non-string dict key and >64-bit integer trigger graceful fallbacks
    payload = {1: "one", "big": 1 << 80, "zh": "中文测试"}
    fmt.write_json(payload, str(target))
    assert fmt.load_json(str(target)) == {"1": "one", "big": 1 << 80, "zh": "中文测试"}

    target_indent2 = tmp_path / "indent2.json"
    fmt.write_json({"k": "v", "n": 42}, str(target_indent2), indent=2)
    assert fmt.load_json(str(target_indent2)) == {"k": "v", "n": 42}

    # Stdlib json path when orjson is unavailable
    monkeypatch.setattr(fmt, "orjson", None)
    fmt.write_json({"k": "v", "n": 42}, str(target), indent=4)
    assert json.loads(target.read_text(encoding="utf-8")) == {"k": "v", "n": 42}
    assert fmt.load_json(str(target)) == {"k": "v", "n": 42}
    assert fmt.load_json(str(tmp_path / "does_not_exist.json")) is None
