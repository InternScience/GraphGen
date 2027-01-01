"""Unit tests for NetworkXStorage connected component queries."""

import networkx as nx

from graphgen.storage.graph.networkx_storage import NetworkXStorage


def test_get_connected_components_directed_graph_undirected_false(tmp_path):
    storage = NetworkXStorage(working_dir=str(tmp_path), namespace="directed")
    storage._graph = nx.DiGraph()
    storage.upsert_node("A", {})
    storage.upsert_node("B", {})
    storage.upsert_node("C", {})
    storage.upsert_node("D", {})
    storage.upsert_node("E", {})
    storage.upsert_edge("A", "B", {})
    storage.upsert_edge("B", "C", {})
    storage.upsert_edge("D", "C", {})

    directed_comps = storage.get_connected_components(undirected=False)
    assert {frozenset(c) for c in directed_comps} == {
        frozenset({"A", "B", "C", "D"}),
        frozenset({"E"}),
    }


def test_get_connected_components_directed_graph_undirected_true(tmp_path):
    storage = NetworkXStorage(working_dir=str(tmp_path), namespace="directed_undir")
    storage._graph = nx.DiGraph()
    storage.upsert_node("A", {})
    storage.upsert_node("B", {})
    storage.upsert_node("C", {})
    storage.upsert_edge("A", "B", {})

    undirected_comps = storage.get_connected_components(undirected=True)
    assert {frozenset(c) for c in undirected_comps} == {
        frozenset({"A", "B"}),
        frozenset({"C"}),
    }


def test_get_connected_components_empty_graph(tmp_path):
    storage = NetworkXStorage(working_dir=str(tmp_path), namespace="empty_dir")
    assert storage.get_connected_components(undirected=True) == []
    assert storage.get_connected_components(undirected=False) == []

    storage._graph = nx.DiGraph()
    assert storage.get_connected_components(undirected=True) == []
    assert storage.get_connected_components(undirected=False) == []


def test_get_connected_components_undirected_graph(tmp_path):
    storage = NetworkXStorage(working_dir=str(tmp_path), namespace="undir")
    storage.upsert_node("A", {})
    storage.upsert_node("B", {})
    storage.upsert_node("C", {})
    storage.upsert_edge("A", "B", {})

    expected = {frozenset({"A", "B"}), frozenset({"C"})}
    assert {
        frozenset(c) for c in storage.get_connected_components(undirected=True)
    } == expected
    assert {
        frozenset(c) for c in storage.get_connected_components(undirected=False)
    } == expected
