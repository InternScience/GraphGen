import random
import shutil
import tempfile

import pytest

from graphgen.models.partitioner.ece_partitioner import ECEPartitioner
from graphgen.storage.graph.networkx_storage import NetworkXStorage


def _make_storage():
    tmpdir = tempfile.mkdtemp(prefix="gg_ece_ut_")
    return tmpdir, NetworkXStorage(working_dir=tmpdir, namespace="ece")


def test_ece_rejected_seed_does_not_poison_shared_units():
    """
    When a seed stops early due to max_tokens_per_community and fails
    min_units_per_community, it must NOT mark visited units as globally used,
    so subsequent seeds can still include shared edges/nodes that fit within
    the token budget.
    """
    tmpdir, storage = _make_storage()
    try:
        # Chain: n0(35) --e0(5)-- n1(10) --e1(5)-- n2(10)
        # n0 has lowest loss so it is seeded first: adds n0(35) + e0(5) = 40,
        # cannot add n1(10) under max_tokens=40 -> len=2 < min_units=3 (rejected).
        # Previously n0 and e0 were eagerly poisoned in used_n/used_e, so n1
        # could only form {n1, e1, n2} and permanently dropped e0 even though
        # {n1, e1, n2, e0} fits within 40 tokens (30 <= 40).
        storage.upsert_node("n0", {"length": 35, "loss": 0.01})
        storage.upsert_node("n1", {"length": 10, "loss": 0.20})
        storage.upsert_node("n2", {"length": 10, "loss": 0.25})
        storage.upsert_edge("n0", "n1", {"length": 5, "loss": 0.50})
        storage.upsert_edge("n1", "n2", {"length": 5, "loss": 0.10})

        comms = list(
            ECEPartitioner().partition(
                storage,
                max_units_per_community=10,
                min_units_per_community=3,
                max_tokens_per_community=40,
                unit_sampling="min_loss",
            )
        )

        assert len(comms) == 1
        assert set(comms[0].nodes) == {"n1", "n2"}
        assert set(comms[0].edges) == {("n0", "n1"), ("n1", "n2")}
        total_tokens = sum(storage.get_node(n)["length"] for n in comms[0].nodes) + sum(
            storage.get_edge(u, v)["length"] for u, v in comms[0].edges
        )
        assert total_tokens == 30
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_ece_respects_max_tokens_when_expanding_neighbors():
    tmpdir, storage = _make_storage()
    try:
        storage.upsert_node("a", {"length": 40, "loss": 0.1})
        storage.upsert_node("b", {"length": 40, "loss": 0.2})
        storage.upsert_node("c", {"length": 15, "loss": 0.3})
        storage.upsert_edge("a", "b", {"length": 50, "loss": 0.1})
        storage.upsert_edge("a", "c", {"length": 10, "loss": 0.2})

        comms = list(
            ECEPartitioner().partition(
                storage,
                max_units_per_community=10,
                min_units_per_community=2,
                max_tokens_per_community=70,
                unit_sampling="min_loss",
            )
        )

        assert len(comms) == 1
        comm = comms[0]
        assert set(comm.nodes) == {"a", "c"}
        assert set(comm.edges) == {("a", "c")}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_ece_sampling_strategies_preserve_loss_preference():
    tmpdir, storage = _make_storage()
    try:
        # Center node has lowest loss so it is seeded first under min_loss,
        # connected to 4 leaves with distinct edge losses.
        storage.upsert_node("hub", {"length": 10, "loss": 0.05})
        for idx, loss in enumerate([0.4, 0.1, 0.3, 0.2]):
            nid = f"leaf{idx}"
            storage.upsert_node(nid, {"length": 10, "loss": loss})
            storage.upsert_edge("hub", nid, {"length": 5, "loss": loss})

        # min_loss with max_units=3 should pick hub + lowest-loss edge (0.1) + leaf1
        min_comms = list(
            ECEPartitioner().partition(
                storage,
                max_units_per_community=3,
                min_units_per_community=1,
                unit_sampling="min_loss",
            )
        )
        assert any(
            c.nodes[0] == "hub" and c.edges[0] == ("hub", "leaf1") for c in min_comms
        )

        max_comms = list(
            ECEPartitioner().partition(
                storage,
                max_units_per_community=3,
                min_units_per_community=1,
                unit_sampling="max_loss",
            )
        )
        all_n = {n for c in max_comms for n in c.nodes}
        all_e = {e for c in max_comms for e in c.edges}
        assert all_n == {"hub", "leaf0", "leaf1", "leaf2", "leaf3"}
        assert len(all_e) == 4
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_ece_handles_edge_seed_id_and_invalid_args():
    tmpdir, storage = _make_storage()
    try:
        with pytest.raises(ValueError, match="Invalid edge sampling"):
            list(ECEPartitioner().partition(storage, unit_sampling="invalid"))

        storage.upsert_node("a", {"length": 5, "loss": 0.1})
        storage.upsert_node("b", {"length": 5, "loss": 0.2})
        storage.upsert_edge("a", "b", {"length": 3, "loss": 0.05})

        # Edge ("a", "b") has lowest loss so it becomes the community seed
        comms = list(
            ECEPartitioner().partition(
                storage,
                max_units_per_community=10,
                min_units_per_community=1,
                unit_sampling="min_loss",
            )
        )
        assert len(comms) == 1
        assert comms[0].id == frozenset(("a", "b"))
        assert comms[0].nodes == ["a", "b"]
        assert comms[0].edges == [("a", "b")]
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_ece_zero_get_neighbors_calls_and_large_component_coverage():
    tmpdir, storage = _make_storage()
    try:

        def _forbid_neighbors(_node_id):
            raise AssertionError("ECEPartitioner should not call g.get_neighbors()")

        storage.get_neighbors = _forbid_neighbors
        rng = random.Random(123)
        n_nodes = 200
        for i in range(n_nodes):
            storage.upsert_node(
                f"n{i}", {"length": rng.randint(5, 20), "loss": rng.random()}
            )
        for i in range(n_nodes - 1):
            storage.upsert_edge(
                f"n{i}",
                f"n{i + 1}",
                {"length": rng.randint(5, 15), "loss": rng.random()},
            )
        for _ in range(100):
            u = rng.randrange(n_nodes)
            v = rng.randrange(n_nodes)
            if u != v:
                storage.upsert_edge(
                    f"n{u}",
                    f"n{v}",
                    {"length": rng.randint(5, 15), "loss": rng.random()},
                )

        random.seed(123)
        comms = list(
            ECEPartitioner().partition(
                storage,
                max_units_per_community=10,
                min_units_per_community=1,
                unit_sampling="random",
            )
        )
        covered_nodes = {n for c in comms for n in c.nodes}
        covered_edges = {e for c in comms for e in c.edges}
        assert len(covered_nodes) == n_nodes
        assert len(covered_edges) == storage.get_edge_count()
        for c in comms:
            assert 1 <= len(c.nodes) + len(c.edges) <= 10
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
