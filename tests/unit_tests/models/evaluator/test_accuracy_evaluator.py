"""Unit tests for AccuracyEvaluator response parsing."""

import asyncio

import pytest

from graphgen.models.evaluator.triple.accuracy_evaluator import AccuracyEvaluator


class _QueueLLM:
    def __init__(self, responses):
        self._responses = list(responses)

    async def generate_answer(self, prompt):
        return self._responses.pop(0)


def test_evaluate_parses_json_wrapped_in_brace_prose():
    entity_resp = (
        "The entity {Alice} was checked:\n"
        "```json\n"
        '{"accuracy": 0.9, "completeness": 0.85, "precision": 0.8, "overall_score": 0.85}\n'
        "```\n"
        "Note: {verified}"
    )
    relation_resp = (
        "Summary {ok}:\n"
        '{"accuracy": 0.75, "completeness": 0.7, "precision": 0.8, "overall_score": 0.75}'
    )
    evaluator = AccuracyEvaluator(_QueueLLM([entity_resp, relation_resp]))

    result = asyncio.run(
        evaluator.evaluate(("Alice works at Acme.", [{"name": "Alice"}], []))
    )

    assert result["entity_accuracy"]["accuracy"] == pytest.approx(0.9)
    assert result["relation_accuracy"]["accuracy"] == pytest.approx(0.75)


@pytest.mark.parametrize(
    "bad_response",
    [
        "Result: {bad} trailing",
        "Result: {not valid json",
        "[1, 2, 3]",
        "",
        "   ",
        None,
    ],
)
def test_evaluate_falls_back_on_malformed_or_non_string_response(bad_response):
    evaluator = AccuracyEvaluator(_QueueLLM([bad_response, bad_response]))

    result = asyncio.run(evaluator.evaluate(("chunk content", [], [])))

    expected_keys = {
        "accuracy",
        "completeness",
        "precision",
        "overall_score",
        "accuracy_reasoning",
        "completeness_reasoning",
        "precision_reasoning",
        "issues",
    }
    assert set(result["entity_accuracy"].keys()) == expected_keys
    assert result["entity_accuracy"]["accuracy"] == 0.0
    assert set(result["relation_accuracy"].keys()) == expected_keys
    assert result["relation_accuracy"]["accuracy"] == 0.0
