"""Live HydraDB checks. Skipped unless HYDRADB_URI and HYDRADB_TOKEN are set.

Each test uses its own namespace and deletes only that namespace.
"""

# Fixture arguments share the fixture's name. That is how pytest injects them.
# pylint: disable=redefined-outer-name

import os
import uuid

import pytest

from graphgen.storage.graph.hydradb_storage import HydraDBStorage

if not os.environ.get("HYDRADB_URI") or not os.environ.get("HYDRADB_TOKEN"):
    pytest.skip(
        "Set HYDRADB_URI and HYDRADB_TOKEN to run HydraDB integration tests",
        allow_module_level=True,
    )


@pytest.fixture
def storage():
    namespace = f"graphgen-it-{uuid.uuid4().hex}"
    store = HydraDBStorage(working_dir="cache", namespace=namespace)
    try:
        yield store
    finally:
        store.clear()
        store.close()


def test_node_upsert_is_idempotent_and_update_merges(storage):
    storage.upsert_node("Apple", {"name": "苹果", "kind": "fruit"})
    storage.upsert_node("Apple", {"name": "雪"})

    assert storage.get_node_count() == 1
    assert storage.get_node("Apple") == {"name": "雪"}
    assert storage.has_node("Apple") is True

    storage.update_node("Apple", {"kind": "fruit", "extra": 1})
    assert storage.get_node("Apple") == {"name": "雪", "kind": "fruit", "extra": 1}
    assert storage.get_all_nodes() == [
        ("Apple", {"name": "雪", "kind": "fruit", "extra": 1})
    ]


def test_edge_upsert_keeps_one_edge_and_updates_data(storage):
    storage.upsert_node("A", {"n": "A"})
    storage.upsert_node("B", {"n": "B"})
    storage.upsert_edge("A", "missing", {"w": 1})
    assert storage.get_edge_count() == 0

    storage.upsert_edge("A", "B", {"w": 1, "note": "first"})
    storage.upsert_edge("A", "B", {"w": 2})

    assert storage.get_edge_count() == 1
    assert storage.edge_degree("A", "B") == 1
    assert storage.has_edge("A", "B") is True
    assert storage.get_edge("A", "B") == {"w": 2}
    assert storage.get_node_edges("A") == [("A", "B", {"w": 2})]
    assert storage.get_all_edges() == [("A", "B", {"w": 2})]

    storage.update_edge("A", "B", {"note": "雪"})
    assert storage.get_edge("A", "B") == {"w": 2, "note": "雪"}
    assert storage.get_edge_count() == 1


def test_inbound_degree_counts_the_anchored_target(storage):
    storage.upsert_node("A", {})
    storage.upsert_node("B", {})
    storage.upsert_node("C", {})
    storage.upsert_edge("B", "A", {"via": "in"})

    assert storage.node_degree("A") == 1
    assert storage.node_degree("B") == 1
    assert storage.node_degree("C") == 0
    assert storage.get_neighbors("A") == ["B"]
    assert storage.get_all_node_degrees()["C"] == 0
    assert set(storage.get_isolated_nodes()) == {"C"}

    storage.upsert_edge("A", "C", {"via": "out"})
    assert storage.node_degree("A") == 2
    assert set(storage.get_neighbors("A")) == {"B", "C"}


def test_namespaces_do_not_collide_and_clear_is_local(storage):
    other_name = f"graphgen-it-{uuid.uuid4().hex}"
    other = HydraDBStorage(working_dir="cache", namespace=other_name)
    try:
        storage.upsert_node("Apple", {"side": "left"})
        other.upsert_node("Apple", {"side": "right"})
        storage.upsert_node("OnlyLeft", {})

        assert storage.get_node("Apple") == {"side": "left"}
        assert other.get_node("Apple") == {"side": "right"}
        assert storage.has_node("OnlyLeft") is True
        assert other.has_node("OnlyLeft") is False
        other.upsert_node("OnlyRight", {})
        other.upsert_edge("Apple", "OnlyRight", {"w": 1})

        storage.clear()
        assert storage.get_node_count() == 0
        assert storage.get_edge_count() == 0
        assert other.get_node("Apple") == {"side": "right"}
        assert other.has_edge("Apple", "OnlyRight") is True
        assert other.get_node_count() == 2
        assert other.get_edge_count() == 1
    finally:
        other.clear()
        other.close()


def test_detach_delete_removes_the_node_and_its_edges(storage):
    storage.upsert_node("A", {"n": "A"})
    storage.upsert_node("B", {"n": "B"})
    storage.upsert_edge("A", "B", {"w": 1})
    storage.upsert_edge("B", "A", {"w": 2})

    storage.delete_node("A")

    assert storage.has_node("A") is False
    assert storage.has_node("B") is True
    assert storage.has_edge("A", "B") is False
    assert storage.has_edge("B", "A") is False
    assert storage.get_edge_count() == 0
    assert storage.get_node_count() == 1


def test_connected_components_include_isolated_nodes(storage):
    for name in ("A", "B", "C", "D"):
        storage.upsert_node(name, {})
    storage.upsert_edge("A", "B", {})
    storage.upsert_edge("B", "C", {})

    components = {
        frozenset(item) for item in storage.get_connected_components(undirected=True)
    }
    assert components == {frozenset({"A", "B", "C"}), frozenset({"D"})}
    directed = {
        frozenset(item) for item in storage.get_connected_components(undirected=False)
    }
    assert directed == components
