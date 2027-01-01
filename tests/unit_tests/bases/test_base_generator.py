"""Unit tests for BaseGenerator.format_generation_results."""

import pytest

from graphgen.bases.base_generator import BaseGenerator
from graphgen.models.generator.multi_answer_generator import MultiAnswerGenerator


@pytest.mark.parametrize("output_format", ["ChatML", "Alpaca", "Sharegpt", "QA_pairs"])
def test_format_generation_results_preserves_multi_answer_list(output_format):
    parsed = MultiAnswerGenerator.parse_response(
        "<qa_pair>"
        "<question>Which options are prime?</question>"
        "<options>A. Two\nB. Four\nC. Five\nD. Six</options>"
        "<answer>A, C</answer>"
        "</qa_pair>"
    )
    assert len(parsed) == 1
    assert "answer" not in parsed[0]
    assert parsed[0]["answers"] == ["A", "C"]

    formatted = BaseGenerator.format_generation_results(parsed[0], output_format)

    if output_format == "ChatML":
        assert formatted["messages"][1]["content"] == "A, C"
    elif output_format == "Alpaca":
        assert formatted["output"] == "A, C"
    elif output_format == "Sharegpt":
        assert formatted["conversations"][1]["value"] == "A, C"
    else:
        assert formatted["answer"] == "A, C"


def test_format_generation_results_keeps_explicit_answer_when_both_present():
    result = {
        "question": "Fill in the blanks.",
        "answer": "alpha, beta",
        "answers": ["alpha", "beta"],
    }

    formatted = BaseGenerator.format_generation_results(result, "QA_pairs")

    assert formatted["answer"] == "alpha, beta"


def test_format_generation_results_handles_empty_answers_list():
    result = {
        "question": "Question with no valid answers",
        "options": {"A": "One", "B": "Two"},
        "answers": [],
    }

    formatted = BaseGenerator.format_generation_results(result, "ChatML")

    assert formatted["messages"][1]["content"] == ""
