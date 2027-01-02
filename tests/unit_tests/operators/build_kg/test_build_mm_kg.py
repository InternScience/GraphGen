"""Unit tests for build_mm_kg operator."""

from graphgen.bases.datatypes import Chunk
from graphgen.operators.build_kg.build_mm_kg import build_mm_kg
from graphgen.storage.graph.networkx_storage import NetworkXStorage


class _FakeTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))


class _FakeLLM:
    def __init__(self, fail_substring: str = ""):
        self.fail_substring = fail_substring
        self.tokenizer = _FakeTokenizer()

    async def generate_answer(self, prompt: str, **kwargs) -> str:
        if self.fail_substring and self.fail_substring in prompt:
            raise RuntimeError("simulated LLM failure")
        return (
            '("entity"<|>"IMG_1"<|>"IMAGE"<|>"An example image")'
            "##"
            '("entity"<|>"PARIS"<|>"LOCATION"<|>"Capital city")'
            "##"
            '("relationship"<|>"IMG_1"<|>"PARIS"<|>"taken in"<|>"0.9")'
            "<|COMPLETE|>"
        )


def test_build_mm_kg_skips_failed_chunk_extractions(tmp_path):
    storage = NetworkXStorage(working_dir=str(tmp_path), namespace="test_mm_partial")
    llm = _FakeLLM(fail_substring="BROKEN_CHUNK")
    chunks = [
        Chunk(
            id="img-1",
            content="",
            type="image",
            metadata={"image_caption": ["Eiffel Tower at sunset"]},
        ),
        Chunk(
            id="img-2",
            content="",
            type="image",
            metadata={"image_caption": ["BROKEN_CHUNK"]},
        ),
    ]

    nodes, edges = build_mm_kg(llm_client=llm, kg_instance=storage, chunks=chunks)

    assert {n["entity_name"] for n in nodes} == {"IMG_1", "PARIS"}
    assert len(edges) == 1
    assert (edges[0]["src_id"], edges[0]["tgt_id"]) == ("IMG_1", "PARIS")
    assert storage.has_node("IMG_1")
    assert storage.has_edge("IMG_1", "PARIS")


def test_build_mm_kg_all_chunks_fail(tmp_path):
    storage = NetworkXStorage(working_dir=str(tmp_path), namespace="test_mm_all_fail")
    llm = _FakeLLM(fail_substring="BROKEN_CHUNK")
    chunks = [
        Chunk(
            id="img-1",
            content="",
            type="image",
            metadata={"image_caption": ["BROKEN_CHUNK"]},
        ),
    ]

    nodes, edges = build_mm_kg(llm_client=llm, kg_instance=storage, chunks=chunks)

    assert nodes == []
    assert edges == []
    assert storage.get_node_count() == 0
