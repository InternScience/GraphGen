import copy
import re
from abc import ABC, abstractmethod
from collections import deque
from functools import lru_cache
from typing import Callable, Iterable, List, Literal, Optional, Pattern, Tuple, Union

from graphgen.bases.datatypes import Chunk
from graphgen.utils.log import logger


@lru_cache(maxsize=256)
def _compile_regex(pattern: str) -> Pattern[str]:
    return re.compile(pattern)


class BaseSplitter(ABC):
    """
    Abstract base class for splitting text into smaller chunks.
    """

    def __init__(
        self,
        chunk_size: int = 1024,
        chunk_overlap: int = 100,
        length_function: Callable[[str], int] = len,
        keep_separator: bool = False,
        add_start_index: bool = False,
        strip_whitespace: bool = True,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length_function = length_function
        self.keep_separator = keep_separator
        self.add_start_index = add_start_index
        self.strip_whitespace = strip_whitespace

    @abstractmethod
    def split_text(self, text: str) -> List[str]:
        """
        Split the input text into smaller chunks.

        :param text: The input text to be chunk.
        :return: A list of text chunks.
        """

    def create_chunks(
        self, texts: List[str], metadatas: Optional[List[dict]] = None
    ) -> List[Chunk]:
        """Create chunks from a list of texts."""
        _metadatas = metadatas or [{}] * len(texts)
        chunks = []
        for i, text in enumerate(texts):
            index = 0
            previous_chunk_len = 0
            for chunk in self.split_text(text):
                metadata = copy.deepcopy(_metadatas[i])
                if self.add_start_index:
                    offset = index + previous_chunk_len - self.chunk_overlap
                    index = text.find(chunk, max(0, offset))
                    metadata["start_index"] = index
                    previous_chunk_len = len(chunk)
                new_chunk = Chunk(content=chunk, metadata=metadata)
                chunks.append(new_chunk)
        return chunks

    def _join_chunks(self, chunks: Iterable[str], separator: str) -> Optional[str]:
        text = separator.join(chunks)
        if self.strip_whitespace:
            text = text.strip()
        if text == "":
            return None
        return text

    def _merge_splits_plain_len(
        self, splits: Iterable[str], separator: str
    ) -> List[str]:
        """O(N) merge fast path when length_function is builtin len."""
        chunk_size = self.chunk_size
        chunk_overlap = self.chunk_overlap
        strip_whitespace = self.strip_whitespace
        separator_len = len(separator)

        chunks: List[str] = []
        current_chunk: deque = deque()
        total = 0

        for d in splits:
            d_len = len(d)
            if total + d_len + (separator_len if current_chunk else 0) > chunk_size:
                if total > chunk_size:
                    logger.warning(
                        "Created a chunk of size %s, which is longer than the specified %s",
                        total,
                        chunk_size,
                    )
                if current_chunk:
                    text = separator.join(current_chunk)
                    if strip_whitespace:
                        text = text.strip()
                    if text:
                        chunks.append(text)
                    while total > chunk_overlap or (
                        total + d_len + (separator_len if current_chunk else 0)
                        > chunk_size
                        and total > 0
                    ):
                        total -= len(current_chunk.popleft()) + (
                            separator_len if len(current_chunk) > 1 else 0
                        )
            total += d_len + (separator_len if current_chunk else 0)
            current_chunk.append(d)

        if current_chunk:
            text = separator.join(current_chunk)
            if strip_whitespace:
                text = text.strip()
            if text:
                chunks.append(text)
        return chunks

    def _merge_splits_with_lengths(
        self, splits: Iterable[Tuple[str, int]], separator: str
    ) -> List[str]:
        """Merge pre-measured (text, length) splits into chunks in O(N) time."""
        if self.length_function is len:
            return self._merge_splits_plain_len((d for d, _ in splits), separator)

        chunk_size = self.chunk_size
        chunk_overlap = self.chunk_overlap
        strip_whitespace = self.strip_whitespace
        separator_len = self.length_function(separator)

        chunks: List[str] = []
        current_chunk: deque = deque()
        current_lens: deque = deque()
        total = 0

        for d, d_len in splits:
            if total + d_len + (separator_len if current_chunk else 0) > chunk_size:
                if total > chunk_size:
                    logger.warning(
                        "Created a chunk of size %s, which is longer than the specified %s",
                        total,
                        chunk_size,
                    )
                if current_chunk:
                    text = separator.join(current_chunk)
                    if strip_whitespace:
                        text = text.strip()
                    if text:
                        chunks.append(text)
                    while total > chunk_overlap or (
                        total + d_len + (separator_len if current_chunk else 0)
                        > chunk_size
                        and total > 0
                    ):
                        total -= current_lens.popleft() + (
                            separator_len if len(current_chunk) > 1 else 0
                        )
                        current_chunk.popleft()
            total += d_len + (separator_len if current_chunk else 0)
            current_chunk.append(d)
            current_lens.append(d_len)

        if current_chunk:
            text = separator.join(current_chunk)
            if strip_whitespace:
                text = text.strip()
            if text:
                chunks.append(text)
        return chunks

    def _merge_splits(self, splits: Iterable[str], separator: str) -> List[str]:
        # We now want to combine these smaller pieces into medium size chunks to send to the LLM.
        if self.length_function is len:
            return self._merge_splits_plain_len(splits, separator)
        length_fn = self.length_function
        return self._merge_splits_with_lengths(
            ((d, length_fn(d)) for d in splits), separator
        )

    @staticmethod
    def _split_text_with_literal(
        text: str, separator: str, keep_separator: Union[bool, Literal["start", "end"]]
    ) -> List[str]:
        """Fast C-level splitting for non-regex literal separators."""
        if not separator:
            return list(text)
        if not keep_separator:
            return [s for s in text.split(separator) if s]
        parts = text.split(separator)
        if keep_separator == "end":
            splits = [p + separator for p in parts[:-1]]
            if parts[-1]:
                splits.append(parts[-1])
            return splits
        splits = [parts[0]] if parts[0] else []
        splits.extend(separator + p for p in parts[1:])
        return splits

    @staticmethod
    def _split_text_with_regex(
        text: str, separator: str, keep_separator: Union[bool, Literal["start", "end"]]
    ) -> List[str]:
        # Now that we have the separator, chunk the text
        if separator:
            if keep_separator:
                # The parentheses in the pattern keep the delimiters in the result.
                _splits = _compile_regex(f"({separator})").split(text)
                n_splits = len(_splits)
                if keep_separator == "end":
                    splits = [
                        _splits[i] + _splits[i + 1] for i in range(0, n_splits - 1, 2)
                    ]
                    if n_splits % 2 == 1 and _splits[-1]:
                        splits.append(_splits[-1])
                else:
                    splits = [_splits[0]] if _splits[0] else []
                    splits.extend(
                        _splits[i] + _splits[i + 1] for i in range(1, n_splits - 1, 2)
                    )
                    if n_splits % 2 == 0 and _splits[-1]:
                        splits.append(_splits[-1])
                return [s for s in splits if s != ""]
            splits = _compile_regex(separator).split(text)
        else:
            splits = list(text)
        return [s for s in splits if s != ""]
