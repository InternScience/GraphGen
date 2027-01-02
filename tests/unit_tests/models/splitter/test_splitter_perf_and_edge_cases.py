from collections import Counter

from graphgen.bases.base_splitter import BaseSplitter
from graphgen.models.splitter.character_splitter import CharacterSplitter
from graphgen.models.splitter.markdown_splitter import MarkdownTextRefSplitter
from graphgen.models.splitter.recursive_character_splitter import (
    ChineseRecursiveTextSplitter,
    RecursiveCharacterSplitter,
)


class _DummySplitter(BaseSplitter):
    def split_text(self, text: str):
        return self._merge_splits(list(text), "")


def test_merge_splits_evaluates_length_function_once_per_split():
    calls = Counter()

    def counting_len(s: str) -> int:
        calls[s] += 1
        return len(s)

    splitter = _DummySplitter(
        chunk_size=20, chunk_overlap=8, length_function=counting_len
    )
    splits = [f"tok{i:02d}" for i in range(40)]
    chunks = splitter._merge_splits(splits, "|")

    assert len(chunks) > 1
    assert all(len(c) <= 20 for c in chunks)
    # Every split and separator is measured exactly once (zero O(K^2) re-measurement)
    assert calls["|"] == 1
    for token in splits:
        assert calls[token] == 1


def test_recursive_splitter_evaluates_tokenizer_once_per_good_split():
    calls = Counter()

    def counting_len(s: str) -> int:
        calls[s] += 1
        return len(s)

    # 200 distinct space-delimited tokens, each shorter than chunk_size=50
    words = [f"w{i:03d}" for i in range(200)]
    text = " ".join(words)
    splitter = RecursiveCharacterSplitter(
        chunk_size=50, chunk_overlap=10, length_function=counting_len
    )
    chunks = splitter.split_text(text)

    assert len(chunks) > 5
    # Every word split is measured exactly once during recursive split + merge
    for word in words:
        expected_key = word if word == words[0] else f" {word}"
        assert calls[expected_key] == 1


def test_split_text_with_regex_no_duplicate_on_even_captures():
    # Standard non-capturing alternation keeps separator once per split
    assert BaseSplitter._split_text_with_regex("abc,def", r"(?:,|; )", "end") == [
        "abc,",
        "def",
    ]
    # Even-length re.split output (internal capturing group) no longer duplicates tail
    res_end = BaseSplitter._split_text_with_regex("abc,def", r"((,))", "end")
    assert res_end.count("abc,") == 1
    assert "".join(res_end).count("def") == 1


def test_split_text_with_literal_matches_regex_for_edge_cases():
    for text in ("", " ", "  ", "a b c", " a b ", "a  b", "line1\n\nline2\n\n"):
        for sep in (" ", "\n\n"):
            for keep in (True, False, "start", "end"):
                assert BaseSplitter._split_text_with_literal(
                    text, sep, keep
                ) == BaseSplitter._split_text_with_regex(text, sep, keep)


def test_chinese_and_markdown_splitters_preserve_bounds():
    zh_text = (
        "第一句内容介绍知识图谱构建流程。第二句解释实体抽取与关系对齐！\n\n" "第三句提出问题？第四句总结全文要点；第五句补充细节说明。"
    ) * 10
    zh_splitter = ChineseRecursiveTextSplitter(chunk_size=80, chunk_overlap=16)
    zh_chunks = zh_splitter.split_text(zh_text)
    assert len(zh_chunks) > 3
    assert all(len(c) <= 80 for c in zh_chunks)
    assert all("\n\n" not in c for c in zh_chunks)

    md_text = (
        "# Title\n\nIntro.\n\n## Part 1\n\nBody text.\n\n***\n\n## Part 2\n\nEnd.\n"
    )
    md_splitter = MarkdownTextRefSplitter(
        chunk_size=40, chunk_overlap=8, is_separator_regex=True
    )
    md_chunks = md_splitter.split_text(md_text)
    assert len(md_chunks) > 1
    assert all(len(c) <= 40 for c in md_chunks)

    char_splitter = CharacterSplitter(
        separator=" ", chunk_size=25, chunk_overlap=5, keep_separator=False
    )
    assert char_splitter.split_text("one two three four five six seven") == [
        "one two three four five",
        "five six seven",
    ]
