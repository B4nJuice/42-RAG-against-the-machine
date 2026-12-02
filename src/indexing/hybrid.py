from collections import defaultdict
from typing import Any, override

from src.chunking.chunk import Chunk
from src.chunking.chunk_list import ChunkList
from src.indexing.bm25 import BM25
from src.indexing.embedder import Embedder
from src.indexing.indexer import Indexer


class Hybrid(Indexer):
    """BM25 + embeddings, fused with Reciprocal Rank Fusion."""
    retrievers: list[Indexer]
    rrf_k: int
    n_candidates: int

    def __init__(
                self,
                chunks: ChunkList,
                rrf_k: int = 500,
                n_candidates: int = 500,
                **embedder_kwargs: Any
            ) -> None:
        super().__init__(chunks)
        self.retrievers = [BM25(chunks), Embedder(chunks, **embedder_kwargs)]
        self.rrf_k = rrf_k
        self.n_candidates = n_candidates

    @override
    def get_best_chunk(self, query: str, k: int) -> list[Chunk]:
        n = max(k, self.n_candidates)
        scores: defaultdict[Chunk, float] = defaultdict(float)

        for retriever in self.retrievers:
            for rank, chunk in enumerate(retriever.get_best_chunk(query, n)):
                scores[chunk] += 1 / (self.rrf_k + rank + 1)

        return sorted(scores, key=scores.__getitem__, reverse=True)[:k]

    @override
    def compute(self) -> None:
        for retriever in self.retrievers:
            retriever.compute()
