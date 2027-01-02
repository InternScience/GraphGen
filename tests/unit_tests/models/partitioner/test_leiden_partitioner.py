"""Unit tests for LeidenPartitioner."""

import random

from graphgen.bases.datatypes import Community
from graphgen.models.partitioner.leiden_partitioner import LeidenPartitioner


class _InMemoryGraph:
    def __init__(self, nodes, edges):
        self._nodes = nodes
        self._edges = edges

    def get_all_nodes(self):
        return self._nodes

    def get_all_edges(self):
        return self._edges


def _make_clustered_graph(num_clusters: int, cluster_size: int, cross_edges: int):
    rng = random.Random(42)
    nodes = []
    edges = []
    for c in range(num_clusters):
        base = c * cluster_size
        for i in range(cluster_size):
            nodes.append((f"N_{base + i}", {"description": f"node {base + i}"}))
        for i in range(cluster_size - 1):
            edges.append(
                (f"N_{base + i}", f"N_{base + i + 1}", {"description": "intra"})
            )
        for _ in range(cluster_size):
            u = rng.randrange(cluster_size)
            v = rng.randrange(cluster_size)
            if u != v:
                edges.append(
                    (f"N_{base + u}", f"N_{base + v}", {"description": "rand"})
                )
    total_nodes = num_clusters * cluster_size
    for _ in range(cross_edges):
        u = rng.randrange(total_nodes)
        v = rng.randrange(total_nodes)
        if u != v:
            edges.append((f"N_{u}", f"N_{v}", {"description": "cross"}))
    return nodes, edges


def test_leiden_partition_empty_and_isolated_graphs():
    partitioner = LeidenPartitioner()

    assert partitioner.partition(_InMemoryGraph([], [])) == []
    assert partitioner.partition(_InMemoryGraph([], []), use_lcc=True) == []
    assert partitioner.partition(_InMemoryGraph([("A", {}), ("B", {})], [])) == []
    assert (
        partitioner.partition(_InMemoryGraph([("A", {}), ("B", {})], []), use_lcc=True)
        == []
    )

    # Self-loop-only component is preserved cleanly
    self_loop_comms = partitioner.partition(
        _InMemoryGraph([("A", {})], [("A", "A", {})]), max_size=None
    )
    assert len(self_loop_comms) == 1
    assert self_loop_comms[0].nodes == ["A"]
    assert self_loop_comms[0].edges == [("A", "A")]


def test_leiden_partition_preserves_intra_community_edges_and_excludes_cross():
    # Two disconnected triangles -> must yield 2 communities with 3 edges each
    nodes = [(n, {}) for n in ("A", "B", "C", "D", "E", "F")]
    edges = [
        ("A", "B", {}),
        ("B", "C", {}),
        ("C", "A", {}),
        ("D", "E", {}),
        ("E", "F", {}),
        ("F", "D", {}),
    ]
    communities = LeidenPartitioner().partition(_InMemoryGraph(nodes, edges))

    assert len(communities) == 2
    for comm in communities:
        assert len(comm.nodes) == 3
        assert len(comm.edges) == 3
        node_set = set(comm.nodes)
        assert all(u in node_set and v in node_set for u, v in comm.edges)


def test_leiden_partition_respects_max_size_and_use_lcc():
    nodes, edges = _make_clustered_graph(num_clusters=4, cluster_size=8, cross_edges=3)
    # Add an isolated node to verify LCC filtering
    nodes.append(("ISOLATED", {}))
    graph = _InMemoryGraph(nodes, edges)
    partitioner = LeidenPartitioner()

    comms_split = partitioner.partition(graph, max_size=4, use_lcc=False)
    all_seen_nodes = []
    for comm in comms_split:
        assert len(comm.nodes) <= 4
        node_set = set(comm.nodes)
        assert all(u in node_set and v in node_set for u, v in comm.edges)
        all_seen_nodes.extend(comm.nodes)
    assert "ISOLATED" not in all_seen_nodes
    assert len(all_seen_nodes) == 32
    assert len(set(all_seen_nodes)) == 32

    comms_lcc = partitioner.partition(graph, max_size=4, use_lcc=True)
    lcc_nodes = {n for comm in comms_lcc for n in comm.nodes}
    assert "ISOLATED" not in lcc_nodes
    assert len(lcc_nodes) == 32
    for comm in comms_lcc:
        assert len(comm.nodes) <= 4
        node_set = set(comm.nodes)
        assert all(u in node_set and v in node_set for u, v in comm.edges)


def test_leiden_partition_no_max_size_limit():
    # Two disconnected triangles (cliques) -> Leiden keeps each clique intact when max_size=None
    nodes = [(n, {}) for n in ("A", "B", "C", "D", "E", "F")]
    edges = [
        ("A", "B", {}),
        ("B", "C", {}),
        ("C", "A", {}),
        ("D", "E", {}),
        ("E", "F", {}),
        ("F", "D", {}),
    ]
    comms = LeidenPartitioner().partition(
        _InMemoryGraph(nodes, edges), max_size=None, use_lcc=False
    )
    assert len(comms) == 2
    assert sum(len(c.nodes) for c in comms) == 6
    assert sum(len(c.edges) for c in comms) == len(edges)


def test_leiden_partition_matches_reference_edge_grouping():
    nodes, edges = _make_clustered_graph(
        num_clusters=10, cluster_size=6, cross_edges=15
    )
    graph = _InMemoryGraph(nodes, edges)
    partitioner = LeidenPartitioner()

    node2cid = partitioner._run_leiden(nodes, edges, use_lcc=False, random_seed=42)
    node2cid = partitioner._split_communities(node2cid, max_size=4)
    cid2nodes = {}
    for node_id, cid in node2cid.items():
        cid2nodes.setdefault(cid, []).append(node_id)
    expected = [
        (
            cid,
            cnodes,
            [(u, v) for u, v, _ in edges if u in set(cnodes) and v in set(cnodes)],
        )
        for cid, cnodes in cid2nodes.items()
    ]

    actual_comms = partitioner.partition(
        graph, max_size=4, use_lcc=False, random_seed=42
    )
    actual = [(c.id, c.nodes, c.edges) for c in actual_comms]
    assert actual == expected
    assert all(isinstance(c, Community) for c in actual_comms)
