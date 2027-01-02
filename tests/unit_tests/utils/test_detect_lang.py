from unittest.mock import patch

import pytest

from graphgen.utils import detect_lang
from graphgen.utils.detect_lang import detect_if_chinese, detect_main_language


def _reference_detect_main_language(text: str) -> str:
    chinese_count = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    english_count = sum(1 for char in text if char.isascii() and char.isalpha())
    total = chinese_count + english_count
    if total == 0:
        return "en"
    return "zh" if chinese_count / total >= 0.5 else "en"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   \t\n12345!@#",
        "Hello, World! 12345",
        "你好世界",
        "你好世界 Hello",
        "Hello 世界",
        "a中",
        "ab中",
        "Café résumé naïve — “quoted” 12345",
        "Café 你好世界",
        "Café 你好",
        # Boundary CJK code points
        "\u4dff\u4e00\u9fff\ua000",
        # Non-BMP characters (UTF-16 surrogate pairs in utf-16-le)
        "😀" * 600 + "hello",
        "𠀀" * 600 + "你好",
        "😀" * 600 + "你好世界" * 100,
        # Long strings exercising the >= 512 SIMD path
        "The quick brown fox jumps over the lazy dog. " * 50,
        "人工智能知识图谱构建与高性能图计算引擎基准测试。" * 50,
        "GraphGen 知识图谱 high performance 12345 测试。" * 50,
        "Café résumé naïve — “quoted” text " * 50,
        "é" * 600 + "中文" * 10,
        "é" * 600 + "中文" * 20,
    ],
)
def test_detect_main_language_matches_reference_exactly(text):
    expected = _reference_detect_main_language(text)
    assert detect_main_language(text) == expected


def test_detect_main_language_fallback_without_numpy():
    long_zh = "人工智能知识图谱构建与高性能图计算引擎基准测试。" * 50
    long_en = "Café résumé naïve — “quoted” text " * 50
    with patch.object(detect_lang, "_np", None):
        assert detect_main_language(long_zh) == "zh"
        assert detect_main_language(long_en) == "en"
        assert detect_main_language("plain ascii") == "en"


def test_detect_main_language_rejects_non_str():
    with pytest.raises(AssertionError):
        detect_main_language(None)  # type: ignore[arg-type]
    with pytest.raises(AssertionError):
        detect_main_language(123)  # type: ignore[arg-type]


def test_detect_if_chinese():
    assert detect_if_chinese("") is False
    assert detect_if_chinese("plain ascii 123!") is False
    assert detect_if_chinese("Café résumé naïve — “quoted”") is False
    assert detect_if_chinese("😀" * 600) is False
    assert detect_if_chinese("hello \u4e00 world") is True
    assert detect_if_chinese("hello \u9fff world") is True
    assert detect_if_chinese("hello \u4dff\ua000 world") is False
    with pytest.raises(AssertionError):
        detect_if_chinese(None)  # type: ignore[arg-type]
