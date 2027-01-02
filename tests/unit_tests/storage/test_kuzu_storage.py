import shutil
import tempfile

import pytest

from graphgen.storage.graph.kuzu_storage import KuzuStorage

pytest.importorskip("kuzu")


def _make_storage():
    tmpdir = tempfile.mkdtemp(prefix="gg_kuzu_ut_")
    return tmpdir, KuzuStorage(working_dir=tmpdir, namespace="test_graph")


def test_kuzu_upsert_edge_insert_update_and_missing_nodes(capsys):
    tmpdir, storage = _make_storage()
    try:
        storage.upsert_node("a", {"description": "node a"})
        storage.upsert_node("b", {"description": "node b"})

        # Insert new edge
        storage.upsert_edge("a", "b", {"description": "v1", "weight": 1})
        assert storage.has_edge("a", "b")
        assert storage.get_edge_count() == 1
        assert storage.get_edge("a", "b") == {"description": "v1", "weight": 1}

        # Update existing edge without creating a duplicate
        storage.upsert_edge("a", "b", {"description": "v2", "weight": 2})
        assert storage.get_edge_count() == 1
        assert storage.get_edge("a", "b") == {"description": "v2", "weight": 2}

        # Missing target node logs warning and does not insert
        storage.upsert_edge("a", "missing", {"description": "bad"})
        captured = capsys.readouterr()
        assert "do not exist" in captured.out
        assert storage.get_edge_count() == 1

        # Missing source node logs warning and does not insert
        storage.upsert_edge("missing", "b", {"description": "bad"})
        captured = capsys.readouterr()
        assert "do not exist" in captured.out
        assert storage.get_edge_count() == 1
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_kuzu_upsert_edge_invalid_json_does_not_mutate_db(capsys):
    tmpdir, storage = _make_storage()
    try:
        storage.upsert_node("a", {"description": "a"})
        storage.upsert_node("b", {"description": "b"})

        storage.upsert_edge("a", "b", {"bad": object()})
        captured = capsys.readouterr()
        assert "Error serializing JSON" in captured.out
        assert storage.get_edge_count() == 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_kuzu_get_connected_components_avoids_degree_join_and_handles_topologies():
    tmpdir, storage = _make_storage()
    try:
        # Empty graph
        assert storage.get_connected_components() == []
        assert storage.get_node_count() == 0
        assert storage.get_edge_count() == 0

        # Build two chains, one cycle, one self-loop, and one isolated node:
        # Component 1: a -> b -> c -> b
        # Component 2: x -> y, x -> x
        # Component 3: z (isolated)
        for nid in ("a", "b", "c", "x", "y", "z"):
            storage.upsert_node(nid, {"description": f"node {nid}"})
        for src, dst in (("a", "b"), ("b", "c"), ("c", "b"), ("x", "y"), ("x", "x")):
            storage.upsert_edge(src, dst, {"weight": 1})

        def _forbid_degrees():
            raise AssertionError(
                "get_connected_components should not call get_all_node_degrees()"
            )

        storage.get_all_node_degrees = _forbid_degrees

        expected = {frozenset({"a", "b", "c"}), frozenset({"x", "y"}), frozenset({"z"})}
        assert {
            frozenset(c) for c in storage.get_connected_components(undirected=True)
        } == expected
        assert {
            frozenset(c) for c in storage.get_connected_components(undirected=False)
        } == expected
        assert storage.get_isolated_nodes() == ["z"]
        assert set(storage.get_neighbors("b")) == {"a", "c"}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
