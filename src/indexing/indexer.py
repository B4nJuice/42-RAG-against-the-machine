"""Abstract base class of the retrieval indexers."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import wraps
from typing import Any, cast

from src.chunking.chunk import Chunk
from src.chunking.chunk_list import ChunkList
from src.utils.logger import Logger, LogLevel


class Indexer(ABC):
    """Base class of every indexer.

    Parameters
    ----------
    chunks : ChunkList
        Chunks to index.

    Attributes
    ----------
    chunks : ChunkList
        Indexed chunks.
    _cache : dict[tuple[str, int], Any]
        Results of methods decorated with ``chunk_cache``.
    """

    chunks: ChunkList
    _cache: dict[tuple[str, int], Any]

    def __init__(self, chunks: ChunkList) -> None:
        """Store the chunks and create an empty cache."""
        self.chunks = chunks
        self._cache = {}

    @staticmethod
    def chunk_cache[T](method: Callable[..., T]) -> Callable[..., T]:
        """Cache the result of a method for the current chunk list.

        The cache key is the method qualified name and the chunk list key,
        so the result is computed once per set of chunks. Arguments are
        not part of the key.

        Parameters
        ----------
        method : Callable[..., T]
            Method to decorate.

        Returns
        -------
        Callable[..., T]
            Decorated method.
        """
        @wraps(method)
        def wrapper(self: 'Indexer', *args: Any, **kwargs: Any) -> T:
            """Return the cached result, computing it on first call."""
            key = (method.__qualname__, self.chunks.get_key())
            if key not in self._cache:
                self._cache[key] = method(self, *args, **kwargs)
            return cast(T, self._cache[key])
        return wrapper

    @classmethod
    def from_file(cls, chunk_path: str, **kwargs: Any) -> 'Indexer':
        """Create an indexer from a chunk file.

        Parameters
        ----------
        chunk_path : str
            Path to the JSON chunk file.
        **kwargs : Any
            Keyword arguments passed to the indexer constructor.

        Returns
        -------
        Indexer
            Indexer over the loaded chunks.
        """
        return cls(chunks=ChunkList.from_file(chunk_path), **kwargs)

    def search(self, query: str, k: int) -> list[Chunk]:
        """Return the top-k chunks for a query.

        Logs a debug message when fewer than k chunks are available.

        Parameters
        ----------
        query : str
            Search query.
        k : int
            Number of chunks to return.

        Returns
        -------
        list[Chunk]
            Best chunks, best match first.
        """
        chunks: list[Chunk] = self.get_best_chunk(query, k)

        if len(chunks) < k:
            Logger.log(
                f"Only {len(chunks)} chunk(s) available for top {k}.",
                LogLevel.DEBUG
            )

        return chunks

    @abstractmethod
    def get_best_chunk(self, query: str, k: int) -> list[Chunk]:
        """Return the k chunks that best match a query.

        Parameters
        ----------
        query : str
            Search query.
        k : int
            Number of chunks to return.

        Returns
        -------
        list[Chunk]
            Best chunks, best match first.
        """
        pass

    @abstractmethod
    def compute(self) -> None:
        """Build the index; called once before searching."""
        pass
