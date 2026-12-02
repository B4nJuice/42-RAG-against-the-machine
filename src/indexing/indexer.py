from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import wraps
from typing import Any

from src.chunking.chunk import Chunk
from src.chunking.chunk_list import ChunkList
from src.utils.logger import Logger, LogLevel
from src.utils.models import MinimalSearchResults, StudentSearchResults
from src.utils.result_manager import ResultManager
from src.utils.terminal import Colors, TerminalStyler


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

    def search(
                self,
                query: str,
                k: int = 10,
                output_path: str = "data/processed/search_results.json",
                no_output: bool = False
            ) -> list[Chunk]:
        scores: list[Chunk] = self.get_best_chunk(query, k)

        top_k = min(k, len(scores))

        if top_k != k:
            Logger.log(f"Impossible to retrieve top {k} sources because there\
    is only {top_k} chunks.", LogLevel.DEBUG)

        if no_output:
            return scores

        search_results = StudentSearchResults(
            search_results = [
                MinimalSearchResults(
                    question_id = "None",
                    question = query,
                    retrieved_sources = [c.minimal_source for c in scores]
                )
            ],
        k = k)

        Logger.log(f"Top {top_k} sources for \"{query}\" :")

        for top, chunk in enumerate(scores):
            Logger.log(
                TerminalStyler.colored_text(
                    [Colors.BLUE], f"[{top + 1}] "
                ) + chunk.file_path + f" [{chunk.start_index}:{chunk.end_index}]"
            )

        ResultManager.store_result(output_path, search_results)

        return scores

    @abstractmethod
    def get_best_chunk(self, query: str, k: int) -> list[Chunk]:
        pass

    @abstractmethod
    def compute(self) -> None:
        pass
