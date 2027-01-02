import random

from graphgen.bases.base_partitioner import BasePartitioner
from graphgen.bases.base_storage import BaseGraphStorage
from graphgen.bases.datatypes import Community
from graphgen.models.partitioner.quintuple_partitioner import QuintuplePartitioner
from graphgen.models.partitioner.triple_partitioner import TriplePartitioner
from graphgen.storage.graph.networkx_storage import NetworkXStorage


class _CountingGraph(BaseGraphStorage):
    """Minimal in-memory BaseGraphStorage tracking point-lookup vs bulk calls."""

    def __init__(self, nodes, edges, *, directed=False, fail_bulk=False):
        super().__init__(working_dir="", namespace="counting")
        self._nodes = dict(nodes)
        self._edges = list(edges)
        self._directed = directed
        self._fail_bulk = fail_bulk
        self.get_node_calls = 0
        self.get_edge_calls = 0
        self.get_neighbors_calls = 0
        self.get_all_edges_calls = 0

    def is_directed(self) -> bool:
        return self._directed

    def has_node(self, node_id: str) -> bool:
        return node_id in self._nodes

    def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        return any(
            (u, v) == (source_node_id, target_node_id) for u, v, _ in self._edges
        )

    def node_degree(self, node_id: str) -> int:
        return len(self.get_neighbors(node_id))

    def get_all_node_degrees(self):
        return {nid: self.node_degree(nid) for nid in self._nodes}

    def get_node(self, node_id: str):
        self.get_node_calls += 1
        return self._nodes.get(node_id)

    def update_node(self, node_id: str, node_data):
        self._nodes[node_id] = node_data

    def get_all_nodes(self):
        return list(self._nodes.items())

    def get_node_count(self) -> int:
        return len(self._nodes)

    def get_edge(self, source_node_id: str, target_node_id: str):
        self.get_edge_calls += 1
        for u, v, data in self._edges:
            if (u, v) == (source_node_id, target_node_id):
                return data
        return None

    def update_edge(self, source_node_id: str, target_node_id: str, edge_data):
        pass

    def get_all_edges(self):
        self.get_all_edges_calls += 1
        if self._fail_bulk:
            raise NotImplementedError
        return list(self._edges)

    def get_edge_count(self) -> int:
        return len(self._edges)

    def get_node_edges(self, source_node_id: str):
        return [
            (u, v)
            for u, v, _ in self._edges
            if u == source_node_id or v == source_node_id
        ]

    def upsert_node(self, node_id: str, node_data):
        self._nodes[node_id] = node_data

    def upsert_edge(self, source_node_id: str, target_node_id: str, edge_data):
        self._edges.append((source_node_id, target_node_id, edge_data))

    def delete_node(self, node_id: str):
        self._nodes.pop(node_id, None)

    def get_neighbors(self, node_id: str):
        self.get_neighbors_calls += 1
        if self._directed:
            return [v for u, v, _ in self._edges if u == node_id]
        out = []
        for u, v, _ in self._edges:
            if u == node_id:
                out.append(v)
            elif v == node_id:
                out.append(u)
        return out

    def reload(self):
        pass

    def get_connected_components(self, undirected: bool = True):
        return [set(self._nodes.keys())] if self._nodes else []


def test_partitioners_do_not_pollute_global_random_state():
    random.seed(987654)
    expected_state = random.getstate()
    expected_next = random.random()

    # Restore and verify importing/instantiating/running leaves global RNG untouched
    random.seed(987654)
    g = _CountingGraph(
        nodes=[
            ("a", {"d": "1"}),
            ("b", {"d": "2"}),
            ("c", {"d": "3"}),
            ("iso", {"d": "4"}),
        ],
        edges=[("a", "b", {"w": 1}), ("b", "c", {"w": 2})],
    )
    triples_1 = list(TriplePartitioner().partition(g))
    triples_2 = list(TriplePartitioner(seed=42).partition(g))
    assert triples_1 == triples_2
    assert random.getstate() == expected_state
    assert random.random() == expected_next

    import importlib

    from graphgen.models.partitioner import quintuple_partitioner

    random.seed(987654)
    importlib.reload(quintuple_partitioner)
    assert random.getstate() == expected_state
    assert random.random() == expected_next


def test_triple_and_quintuple_partitioners_avoid_n_plus_1_and_isolated_nodes():
    g = _CountingGraph(
        nodes=[("a", {}), ("b", {}), ("c", {}), ("d", {}), ("iso", {})],
        edges=[
            ("a", "b", {"id": 1}),
            ("b", "c", {"id": 2}),
            ("c", "d", {"id": 3}),
            ("a", "a", {"id": 4}),
        ],
    )
    triples = list(TriplePartitioner().partition(g))
    assert len(triples) == 3
    assert g.get_neighbors_calls == 0
    assert g.get_all_edges_calls == 1
    assert all("iso" not in c.nodes for c in triples)

    g2 = _CountingGraph(
        nodes=[("a", {}), ("b", {}), ("c", {}), ("iso", {})],
        edges=[("a", "b", {"id": 1}), ("b", "c", {"id": 2}), ("c", "d", {"id": 3})],
    )
    quints = list(QuintuplePartitioner().partition(g2))
    assert len(quints) == 1
    assert g2.get_neighbors_calls == 0
    assert g2.get_all_edges_calls == 1
    assert "iso" not in quints[0].nodes

    # Fallback to get_neighbors when get_all_edges is unavailable
    g_fallback = _CountingGraph(
        nodes=[("a", {}), ("b", {}), ("c", {})],
        edges=[("a", "b", {"id": 1}), ("b", "c", {"id": 2})],
        fail_bulk=True,
    )
    triples_fb = list(TriplePartitioner().partition(g_fallback))
    assert len(triples_fb) == 2
    assert g_fallback.get_neighbors_calls > 0


def test_communities2batches_matches_community2batch_and_eliminates_n_plus_1(tmp_path):
    storage = NetworkXStorage(working_dir=str(tmp_path), namespace="batch_test")
    for i in range(6):
        storage.upsert_node(f"n{i}", {"description": f"node {i}"})
    storage.upsert_edge("n0", "n1", {"description": "e01"})
    storage.upsert_edge("n2", "n1", {"description": "e21"})  # reversed orientation
    storage.upsert_edge("n2", "n3", {"description": "e23"})
    storage.upsert_edge("n3", "n4", {"description": "e34"})
    storage.upsert_edge("n4", "n5", {"description": "e45"})

    communities = list(TriplePartitioner().partition(storage))
    assert len(communities) == 5

    expected = [BasePartitioner.community2batch(c, storage) for c in communities]
    batched = list(BasePartitioner.communities2batches(communities, storage))
    assert batched == expected

    # Verify exact orientation precedence on directed/bidirectional edge lookup
    g = _CountingGraph(
        nodes=[
            ("n0", {"v": 0}),
            ("n1", {"v": 1}),
            ("n2", {"v": 2}),
            ("n3", {"v": 3}),
            ("n4", {"v": 4}),
        ],
        edges=[
            ("n1", "n0", {"dir": "rev"}),
            ("n0", "n1", {"dir": "fwd"}),
            ("n2", "n3", {"dir": "only_rev"}),
        ],
    )
    comms = [
        Community(
            id="c1",
            nodes=["n0", "n1", "n2"],
            edges=[("n0", "n1"), ("n3", "n2"), ("n1", "n1")],
        ),
        Community(id="c2", nodes=["n3", "n4"], edges=[("n3", "n4")]),
    ]
    expected_directed = [BasePartitioner.community2batch(c, g) for c in comms]
    g.get_node_calls = 0
    g.get_edge_calls = 0
    assert list(BasePartitioner.communities2batches(comms, g)) == expected_directed
    # Bulk lookup path must NOT invoke per-node or per-edge point lookups
    assert g.get_node_calls == 0
    assert g.get_edge_calls == 0

    # Small-list fast path (<= 4 units) avoids full graph scan
    g_tiny = _CountingGraph(
        nodes=[("n0", {"v": 0}), ("n1", {"v": 1})],
        edges=[("n0", "n1", {"e": 1})],
    )
    tiny_batch = list(
        BasePartitioner.communities2batches(
            [Community(id="t", nodes=["n0"], edges=[])], g_tiny
        )
    )
    assert tiny_batch == [([("n0", {"v": 0})], [])]
    assert g_tiny.get_all_edges_calls == 0
    assert g_tiny.get_node_calls == 1

    # Empty input returns empty iterator with zero storage calls
    g_empty = _CountingGraph(nodes=[], edges=[])
    assert list(BasePartitioner.communities2batches([], g_empty)) == []
    assert g_empty.get_all_edges_calls == 0

    # Graceful fallback when get_all_edges raises NotImplementedError
    g_fb = _CountingGraph(
        nodes=[("a", {"v": 1}), ("b", {"v": 2}), ("c", {"v": 3})],
        edges=[("a", "b", {"e": 1}), ("b", "c", {"e": 2})],
        fail_bulk=True,
    )
    comms_fb = [
        Community(id="c1", nodes=["a", "b"], edges=[("a", "b")]),
        Community(id="c2", nodes=["b", "c"], edges=[("b", "c")]),
    ]
    assert list(BasePartitioner.communities2batches(comms_fb, g_fb)) == [
        BasePartitioner.community2batch(c, g_fb) for c in comms_fb
    ]

    # Explicit batch_fetch=False bypasses bulk scan completely
    g_direct = _CountingGraph(
        nodes=[("a", {"v": 1}), ("b", {"v": 2}), ("c", {"v": 3})],
        edges=[("a", "b", {"e": 1}), ("b", "c", {"e": 2})],
    )
    direct_res = list(
        BasePartitioner.communities2batches(comms_fb, g_direct, batch_fetch=False)
    )
    assert direct_res == [
        BasePartitioner.community2batch(c, g_direct) for c in comms_fb
    ]
    assert g_direct.get_all_edges_calls == 0


def test_partition_service_process_uses_batched_conversion(tmp_path):
    from graphgen.operators.partition.partition_service import PartitionService

    g = _CountingGraph(
        nodes=[(f"n{i}", {"description": f"d{i}"}) for i in range(6)],
        edges=[
            ("n0", "n1", {"description": "e01"}),
            ("n1", "n2", {"description": "e12"}),
            ("n2", "n3", {"description": "e23"}),
            ("n3", "n4", {"description": "e34"}),
            ("n4", "n5", {"description": "e45"}),
        ],
    )
    svc = PartitionService.__new__(PartitionService)
    svc.kg_instance = g
    svc.graph_backend = "kuzu"
    svc.method_params = {}
    svc.partitioner = TriplePartitioner()
    svc.working_dir = str(tmp_path)
    svc.op_name = "partition"

    results_gen, meta = svc.process([])
    assert meta == {}
    results = list(results_gen)
    assert len(results) == 5
    assert g.get_neighbors_calls == 0
    assert g.get_node_calls == 0
    assert g.get_edge_calls == 0
    assert (
        g.get_all_edges_calls == 2
    )  # once in partition(), once in communities2batches()

    # NetworkX backend keeps batch_fetch=False so in-memory graph avoids unnecessary bulk scan
    g_nx = _CountingGraph(
        nodes=[(f"n{i}", {"description": f"d{i}"}) for i in range(4)],
        edges=[
            ("n0", "n1", {"description": "e01"}),
            ("n1", "n2", {"description": "e12"}),
            ("n2", "n3", {"description": "e23"}),
        ],
    )
    svc_nx = PartitionService.__new__(PartitionService)
    svc_nx.kg_instance = g_nx
    svc_nx.graph_backend = "networkx"
    svc_nx.method_params = {}
    svc_nx.partitioner = TriplePartitioner()
    svc_nx.working_dir = str(tmp_path)
    svc_nx.op_name = "partition"

    results_nx = list(svc_nx.process([])[0])
    assert len(results_nx) == 3
    assert g_nx.get_all_edges_calls == 1  # only partition(), not communities2batches()
    assert g_nx.get_node_calls > 0
