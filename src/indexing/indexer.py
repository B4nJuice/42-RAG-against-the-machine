from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import wraps
from typing import Any

from src.chunking.chunk import Chunk
from src.chunking.chunk_list import ChunkList
from src.utils.logger import Logger, LogLevel


class Indexer(ABC):
    chunks: ChunkList
    _cache: dict[tuple[str, int], Any]

    def __init__(self, chunks: ChunkList) -> None:
        self.chunks = chunks
        self._cache = {}

    @staticmethod
    def chunk_cache[T](method: Callable[..., T]) -> Callable[..., T]:
        @wraps(method)
        def wrapper(self: 'Indexer', *args: Any, **kwargs: Any) -> T:
            key = (method.__qualname__, self.chunks.get_key())
            if key not in self._cache:
                self._cache[key] = method(self, *args, **kwargs)
            return self._cache[key]
        return wrapper

    @classmethod
    def from_file(cls, chunk_path: str, **kwargs: Any) -> 'Indexer':
        return cls(chunks=ChunkList.from_file(chunk_path), **kwargs)

    def search(self, query: str, k: int) -> list[Chunk]:
        """Return the top-k chunks for a query."""
        chunks: list[Chunk] = self.get_best_chunk(query, k)

        if len(chunks) < k:
            Logger.log(
                f"Only {len(chunks)} chunk(s) available for top {k}.",
                LogLevel.DEBUG
            )

        return chunks

    @abstractmethod
    def get_best_chunk(self, query: str, k: int) -> list[Chunk]:
        pass

    @abstractmethod
    def compute(self) -> None:
        pass
