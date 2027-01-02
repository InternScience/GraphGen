"""Unit tests for evaluate_triple operator."""

from graphgen.operators.evaluate.evaluate_triple import evaluate_triple
from graphgen.storage.kv.json_storage import JsonKVStorage


class _RecordingTripleEvaluator:
    def __init__(self):
        self.seen_tasks = []

    async def evaluate(self, unit: tuple) -> dict:
        self.seen_tasks.append(unit)
        chunk_content, nodes, edges = unit
        return {
            "chunk": chunk_content,
            "num_nodes": len(nodes),
            "num_edges": len(edges),
        }


def test_evaluate_triple_missing_meta_forward_returns_empty_lists(tmp_path):
    src = JsonKVStorage(working_dir=str(tmp_path), namespace="src")
    tgt = JsonKVStorage(working_dir=str(tmp_path), namespace="tgt")
    evaluator = _RecordingTripleEvaluator()

    results = evaluate_triple({"accuracy": evaluator}, src, tgt)

    assert results == {"accuracy": []}
    assert evaluator.seen_tasks == []


def test_evaluate_triple_empty_meta_forward_returns_empty_lists(tmp_path):
    src = JsonKVStorage(working_dir=str(tmp_path), namespace="src")
    tgt = JsonKVStorage(working_dir=str(tmp_path), namespace="tgt")
    tgt.update({"_meta_forward": {}})
    evaluator = _RecordingTripleEvaluator()

    results = evaluate_triple({"accuracy": evaluator}, src, tgt)

    assert results == {"accuracy": []}
    assert evaluator.seen_tasks == []


def test_evaluate_triple_skips_missing_and_invalid_unit_entries(tmp_path):
    src = JsonKVStorage(working_dir=str(tmp_path), namespace="src")
    tgt = JsonKVStorage(working_dir=str(tmp_path), namespace="tgt")
    src.update({"c1": {"content": "Alice knows Bob."}})
    tgt.update(
        {
            "_meta_forward": {"c1": ["u_missing", "u_invalid", "u_node", "u_edge"]},
            "u_invalid": "corrupted",
            "u_node": {"node": {"entity_name": "ALICE"}, "edge": {}},
            "u_edge": {
                "node": {},
                "edge": {"src_id": "ALICE", "tgt_id": "BOB"},
            },
        }
    )
    evaluator = _RecordingTripleEvaluator()

    results = evaluate_triple({"accuracy": evaluator}, src, tgt)

    assert len(results["accuracy"]) == 1
    assert results["accuracy"][0]["num_nodes"] == 1
    assert results["accuracy"][0]["num_edges"] == 1


def test_evaluate_triple_handles_none_unit_ids(tmp_path):
    src = JsonKVStorage(working_dir=str(tmp_path), namespace="src")
    tgt = JsonKVStorage(working_dir=str(tmp_path), namespace="tgt")
    src.update({"c1": {"content": "Empty chunk"}})
    tgt.update({"_meta_forward": {"c1": None}})
    evaluator = _RecordingTripleEvaluator()

    results = evaluate_triple({"accuracy": evaluator}, src, tgt)

    assert len(results["accuracy"]) == 1
    assert results["accuracy"][0]["num_nodes"] == 0
    assert results["accuracy"][0]["num_edges"] == 0
