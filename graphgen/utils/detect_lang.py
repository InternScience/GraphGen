import re

try:
    import numpy as _np
except ImportError:
    _np = None

# ASCII bytes excluding A-Z (65-90) and a-z (97-122), matching `ch.isascii() and ch.isalpha()`.
_NON_ASCII_ALPHA_BYTES = bytes(
    b for b in range(128) if not (65 <= b <= 90 or 97 <= b <= 122)
)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_CJK_LO = 0x4E00
_CJK_HI = 0x9FFF
_SIMD_LENGTH_THRESHOLD = 512


def detect_main_language(text):
    """
    Detect the main language of the text, 'zh' for Chinese, 'en' for English

    :param text:
    :return:
    """
    assert isinstance(text, str)

    # PEP 393 ASCII strings carry an O(1) header flag and cannot contain CJK
    # characters (U+4E00..U+9FFF), so chinese_count == 0 is guaranteed.
    if text.isascii():
        return "en"

    english_count = len(
        text.encode("ascii", "ignore").translate(None, _NON_ASCII_ALPHA_BYTES)
    )

    if _np is not None and len(text) >= _SIMD_LENGTH_THRESHOLD:
        # UTF-16 surrogate code units lie in 0xD800..0xDFFF and never overlap
        # the BMP CJK Unified Ideographs range [0x4E00, 0x9FFF].
        code_units = _np.frombuffer(text.encode("utf-16-le"), dtype=_np.uint16)
        chinese_count = int(
            _np.count_nonzero((code_units >= _CJK_LO) & (code_units <= _CJK_HI))
        )
    else:
        chinese_count = sum(map(len, _CJK_RUN_RE.findall(text)))

    if chinese_count == 0:
        return "en"
    return "zh" if chinese_count >= english_count else "en"


def detect_if_chinese(text):
    """
    Detect if the text contains any Chinese characters

    :param text:
    :return:
    """

    assert isinstance(text, str)
    if text.isascii():
        return False
    return _CJK_CHAR_RE.search(text) is not None
