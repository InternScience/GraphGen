import re
from typing import Any, List, Optional, Pattern, Tuple

from graphgen.bases.base_splitter import BaseSplitter, _compile_regex

_MULTI_NEWLINE_RE: Pattern[str] = re.compile(r"\n{2,}")


class RecursiveCharacterSplitter(BaseSplitter):
    """Splitting text by recursively look at characters.

    Recursively tries to chunk by different characters to find one that works.
    """

    def __init__(
        self,
        separators: Optional[List[str]] = None,
        keep_separator: bool = True,
        is_separator_regex: bool = False,
        **kwargs: Any,
    ) -> None:
        """Create a new TextSplitter."""
        super().__init__(keep_separator=keep_separator, **kwargs)
        self._separators = separators or ["\n\n", "\n", " ", ""]
        self._is_separator_regex = is_separator_regex

    def _split_with_pattern(self, text: str, separator: str) -> List[str]:
        if self._is_separator_regex:
            return self._split_text_with_regex(text, separator, self.keep_separator)
        return self._split_text_with_literal(text, separator, self.keep_separator)

    def _postprocess_chunks(self, chunks: List[str]) -> List[str]:
        return chunks

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Split incoming text and return chunks."""
        final_chunks: List[str] = []
        is_regex = self._is_separator_regex

        # Get appropriate separator to use
        separator = separators[-1]
        new_separators: List[str] = []
        for i, _s in enumerate(separators):
            if _s == "":
                separator = _s
                break
            if is_regex:
                matched = _compile_regex(_s).search(text) is not None
            else:
                matched = _s in text
            if matched:
                separator = _s
                new_separators = separators[i + 1 :]
                break

        splits = self._split_with_pattern(text, separator)

        # Now go merging things, recursively splitting longer texts.
        _good_splits: List[Tuple[str, int]] = []
        _merge_sep = "" if self.keep_separator else separator
        chunk_size = self.chunk_size
        length_fn = self.length_function
        is_plain_len = length_fn is len

        for s in splits:
            s_len = len(s) if is_plain_len else length_fn(s)
            if s_len < chunk_size:
                _good_splits.append((s, s_len))
            else:
                if _good_splits:
                    final_chunks.extend(
                        self._merge_splits_with_lengths(_good_splits, _merge_sep)
                    )
                    _good_splits = []
                if not new_separators:
                    final_chunks.append(s)
                else:
                    final_chunks.extend(self._split_text(s, new_separators))
        if _good_splits:
            final_chunks.extend(
                self._merge_splits_with_lengths(_good_splits, _merge_sep)
            )
        return self._postprocess_chunks(final_chunks)

    def split_text(self, text: str) -> List[str]:
        return self._split_text(text, self._separators)


class ChineseRecursiveTextSplitter(RecursiveCharacterSplitter):
    def __init__(
        self,
        separators: Optional[List[str]] = None,
        keep_separator: bool = True,
        is_separator_regex: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            separators=separators,
            keep_separator=keep_separator,
            is_separator_regex=is_separator_regex,
            **kwargs,
        )
        self._separators = separators or [
            "\n\n",
            "\n",
            "。|！|？",
            r"\.\s|\!\s|\?\s",
            r"；|;\s",
            r"，|,\s",
        ]

    def _split_text_with_regex_from_end(
        self, text: str, separator: str, keep_separator: bool
    ) -> List[str]:
        return self._split_text_with_regex(
            text, separator, "end" if keep_separator else False
        )

    def _split_with_pattern(self, text: str, separator: str) -> List[str]:
        keep_mode = "end" if self.keep_separator else False
        if self._is_separator_regex:
            return self._split_text_with_regex(text, separator, keep_mode)
        return self._split_text_with_literal(text, separator, keep_mode)

    def _postprocess_chunks(self, chunks: List[str]) -> List[str]:
        cleaned: List[str] = []
        for chunk in chunks:
            stripped = chunk.strip()
            if not stripped:
                continue
            if "\n\n" in stripped:
                stripped = _MULTI_NEWLINE_RE.sub("\n", stripped)
            cleaned.append(stripped)
        return cleaned
