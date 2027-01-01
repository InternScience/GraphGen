import json
from typing import Any, Dict

from graphgen.bases import BaseLLMWrapper, BaseTripleEvaluator
from graphgen.templates import ACCURACY_EVALUATION_PROMPT
from graphgen.utils import detect_main_language, logger


class AccuracyEvaluator(BaseTripleEvaluator):
    """Evaluates accuracy of entity recognition and relation extraction using LLM-as-a-Judge.

    For each chunk, uses LLM to evaluate the quality of extracted entities and relations
    by comparing them with the original chunk content. Provides multi-dimensional quality
    scores (accuracy, completeness, precision).
    """

    def __init__(
        self,
        llm_client: BaseLLMWrapper,
    ):
        self.llm_client = llm_client

    @staticmethod
    def _default_evaluation() -> Dict[str, Any]:
        return {
            "accuracy": 0.0,
            "completeness": 0.0,
            "precision": 0.0,
            "overall_score": 0.0,
            "accuracy_reasoning": "Failed to parse LLM response",
            "completeness_reasoning": "",
            "precision_reasoning": "",
            "issues": ["LLM response parsing failed"],
        }

    @classmethod
    def _parse_evaluation_response(cls, response: Any) -> Dict[str, Any]:
        if not isinstance(response, str) or not response.strip():
            logger.warning("Failed to parse LLM response.")
            return cls._default_evaluation()

        text = response.strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        decoder = json.JSONDecoder()
        idx = 0
        while idx < len(text):
            brace_idx = text.find("{", idx)
            if brace_idx == -1:
                break
            try:
                parsed, end_idx = decoder.raw_decode(text, brace_idx)
                if isinstance(parsed, dict):
                    return parsed
                idx = end_idx
            except json.JSONDecodeError:
                idx = brace_idx + 1

        logger.warning("Failed to parse LLM response.")
        return cls._default_evaluation()

    async def evaluate(self, unit: tuple) -> Dict[str, Any]:
        """Evaluate entity and relation extraction quality using LLM-as-a-Judge.

        Returns:
            Dictionary containing entity_accuracy and relation_accuracy metrics.
        """
        chunk_content, nodes, edges = unit
        lang = detect_main_language(chunk_content)

        # node
        prompt = ACCURACY_EVALUATION_PROMPT[lang]["ENTITY"].format(
            chunk_content=chunk_content,
            extracted_entities=json.dumps(nodes, ensure_ascii=False, indent=2),
        )

        response = await self.llm_client.generate_answer(prompt)
        node_evaluation_result = self._parse_evaluation_response(response)

        # edge
        prompt = ACCURACY_EVALUATION_PROMPT[lang]["RELATION"].format(
            chunk_content=chunk_content,
            extracted_relations=json.dumps(edges, ensure_ascii=False, indent=2),
        )
        response = await self.llm_client.generate_answer(prompt)
        edge_evaluation_result = self._parse_evaluation_response(response)

        return {
            "entity_accuracy": node_evaluation_result,
            "relation_accuracy": edge_evaluation_result,
        }
