"""Chunk of a source file and its tokenization helpers."""

import re
import unicodedata
from collections import Counter
from functools import cache
from typing import cast, override

from torch import Tensor

from src.utils.models import ChunkData, MinimalSource


class Chunk:
    """Contiguous slice of a source file.

    Parameters
    ----------
    file_path : str
        Path of the file the chunk comes from.
    content : str
        Text of the chunk.
    start_index : int
        Index of the first character of the chunk in the file.
    end_index : int
        Index just past the last character of the chunk in the file.

    Attributes
    ----------
    file_path : str
        Path of the file the chunk comes from.
    content : str
        Text of the chunk.
    start_index : int
        Index of the first character of the chunk in the file.
    end_index : int
        Index just past the last character of the chunk in the file.
    tensor : Tensor or None
        Embedding of the chunk, set by the semantic indexer.
    """

    file_path: str
    content: str
    start_index: int
    end_index: int
    tensor: Tensor | None

    def __init__(
                self,
                file_path: str,
                content: str,
                start_index: int,
                end_index: int
            ):
        """Store the chunk location and content, without embedding."""
        self.file_path = file_path
        self.content = content
        self.start_index = start_index
        self.end_index = end_index
        self.tensor = None

    def set_tensor(self, tensor: Tensor) -> None:
        """Attach an embedding to the chunk.

        Parameters
        ----------
        tensor : Tensor
            Embedding of the chunk content.
        """
        self.tensor = tensor

    def _key(self) -> tuple[str, int, int, str]:
        """Return the values that identify the chunk.

        Returns
        -------
        tuple[str, int, int, str]
            File path, start index, end index and content.
        """
        return (self.file_path, self.start_index, self.end_index, self.content)

    @override
    def __hash__(self) -> int:
        """Hash the chunk from its identifying values.

        Returns
        -------
        int
            Hash of the chunk key.
        """
        return hash(self._key())

    @override
    def __eq__(self, other: object) -> bool:
        """Compare two chunks by location and content.

        Parameters
        ----------
        other : object
            Object to compare with.

        Returns
        -------
        bool
            True if both chunks have the same key; ``NotImplemented`` if
            ``other`` is not a Chunk.
        """
        if not isinstance(other, Chunk):
            return NotImplemented
        return self._key() == other._key()

    @classmethod
    def from_chunk_data(cls, chunk: ChunkData) -> 'Chunk':
        """Build a chunk from its serialized form.

        Parameters
        ----------
        chunk : ChunkData
            Serialized chunk, as stored in the index file.

        Returns
        -------
        Chunk
            The rebuilt chunk.
        """
        return cls(
                chunk.metadata.file_path,
                chunk.content,
                chunk.metadata.first_character_index,
                chunk.metadata.last_character_index
            )

    @staticmethod
    @cache
    def tokenize(content: str) -> list[str]:
        """Split text into lowercase tokens suited to code search.

        The text is NFKC-normalized and split into alphanumeric words. Each
        word is kept whole, and is also split on underscores and on
        camelCase / digit boundaries, so that ``getUserName`` and
        ``get_user_name`` both match ``user``. Results are cached.

        Parameters
        ----------
        content : str
            Text to tokenize.

        Returns
        -------
        list[str]
            Lowercase tokens, duplicates included.
        """
        text = unicodedata.normalize("NFKC", content)

        raw_tokens = cast(list[str], re.findall(r"[A-Za-z0-9_]+", text))

        tokens: list[str] = []

        for token in raw_tokens:
            lower_token = token.lower()
            tokens.append(lower_token)

            for part in token.split("_"):
                if part and part.lower() != lower_token:
                    tokens.append(part.lower())

            parts = cast(list[str], re.findall(
                r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|$)|[0-9]+",
                token
            ))

            tokens.extend(
                part.lower()
                for part in parts
                if part.lower() != lower_token
            )

        return tokens

    @property
    @cache
    def tokenized_content(self) -> list[str]:
        """list[str]: Tokens of the chunk content (cached)."""
        return self.tokenize(self.content)

    @property
    @cache
    def df(self) -> Counter:
        """Counter: Number of occurrences of each token in the chunk."""
        return Counter(self.tokenized_content)

    @property
    def len(self) -> int:
        """int: Length of the chunk content, in characters."""
        return len(self.content)

    @property
    @cache
    def minimal_source(self) -> MinimalSource:
        """MinimalSource: Location of the chunk in its file (cached)."""
        return(
            MinimalSource(
                file_path = self.file_path,
                first_character_index = self.start_index,
                last_character_index = self.end_index,
            )
        )

    @property
    def chunk_data(self) -> ChunkData:
        """ChunkData: Serializable form of the chunk."""
        return ChunkData(
            content = self.content,
            metadata = self.minimal_source
            )
