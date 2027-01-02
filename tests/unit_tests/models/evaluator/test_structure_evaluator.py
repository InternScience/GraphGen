"""Unit tests for StructureEvaluator."""

from graphgen.models.evaluator.kg.structure_evaluator import StructureEvaluator
from graphgen.storage.graph.networkx_storage import NetworkXStorage


def test_evaluate_empty_graph_returns_zero_metrics(tmp_path):
    storage = NetworkXStorage(working_dir=str(tmp_path), namespace="empty_kg")
    evaluator = StructureEvaluator()

    result = evaluator.evaluate(storage)

    assert result == {
        "total_nodes": 0,
        "total_edges": 0,
        "noise_ratio": 0.0,
        "largest_cc_ratio": 0.0,
        "avg_degree": 0.0,
        "powerlaw_r2": None,
        "is_robust": False,
    }


def test_evaluate_empty_graph_never_robust_even_with_permissive_thresholds(tmp_path):
    storage = NetworkXStorage(
        working_dir=str(tmp_path), namespace="empty_kg_permissive"
    )
    evaluator = StructureEvaluator(
        noise_ratio_threshold=1.0,
        largest_cc_ratio_threshold=0.0,
        avg_degree_min=0.0,
        avg_degree_max=10.0,
        powerlaw_r2_threshold=-1.0,
    )

    result = evaluator.evaluate(storage)

    assert result["is_robust"] is False


def test_evaluate_non_empty_graph_metrics(tmp_path):
    storage = NetworkXStorage(working_dir=str(tmp_path), namespace="small_kg")
    storage.upsert_node("A", {"entity_type": "CONCEPT", "description": "a"})
    storage.upsert_node("B", {"entity_type": "CONCEPT", "description": "b"})
    storage.upsert_node("C", {"entity_type": "CONCEPT", "description": "c"})
    storage.upsert_node("D", {"entity_type": "CONCEPT", "description": "isolated"})
    storage.upsert_edge("A", "B", {"description": "ab"})
    storage.upsert_edge("B", "C", {"description": "bc"})

    result = StructureEvaluator().evaluate(storage)

    assert result["total_nodes"] == 4
    assert result["total_edges"] == 2
    assert result["noise_ratio"] == 0.25
    assert result["largest_cc_ratio"] == 0.75
    assert result["avg_degree"] == 1.0
    assert result["powerlaw_r2"] is None
    assert result["is_robust"] is False


def test_calculate_powerlaw_r2_handles_small_uniform_and_scale_free():
    assert StructureEvaluator._calculate_powerlaw_r2({}) is None
    assert (
        StructureEvaluator._calculate_powerlaw_r2({f"n{i}": 1 for i in range(12)})
        is None
    )

    # 1 hub of degree 10, 2 nodes of degree 2, 10 leaves of degree 1 -> 12 nodes
    degree_map = {"hub": 10, "m1": 2, "m2": 2, **{f"leaf{i}": 1 for i in range(10)}}
    r2 = StructureEvaluator._calculate_powerlaw_r2(degree_map)
    assert r2 is not None
    assert 0.0 <= r2 <= 1.0
