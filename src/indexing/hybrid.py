"""Hybrid retrieval combining BM25 and semantic search."""

from collections import defaultdict
from typing import Any, override

from src.chunking.chunk import Chunk
from src.chunking.chunk_list import ChunkList
from src.indexing.bm25 import BM25
from src.indexing.semantic import Semantic
from src.indexing.indexer import Indexer


class Hybrid(Indexer):
    """BM25 + embeddings, fused with Reciprocal Rank Fusion.

    Parameters
    ----------
    chunks : ChunkList
        Chunks to index.
    rrf_k : int, default 500
        Rank offset of the RRF formula ``1 / (rrf_k + rank)``.
    n_candidates : int, default 500
        Number of chunks taken from each retriever before fusion.
    **semantic_kwargs : Any
        Keyword arguments passed to ``Semantic``.

    Attributes
    ----------
    retrievers : list[Indexer]
        BM25 and semantic indexers.
    rrf_k : int
        Rank offset of the RRF formula.
    n_candidates : int
        Number of chunks taken from each retriever before fusion.
    """

    retrievers: list[Indexer]
    rrf_k: int
    n_candidates: int

    def __init__(
                self,
                chunks: ChunkList,
                rrf_k: int = 500,
                n_candidates: int = 500,
                **semantic_kwargs: Any
            ) -> None:
        """Create the BM25 and semantic retrievers."""
        super().__init__(chunks)
        self.retrievers = [BM25(chunks), Semantic(chunks, **semantic_kwargs)]
        self.rrf_k = rrf_k
        self.n_candidates = n_candidates

    @override
    def get_best_chunk(self, query: str, k: int) -> list[Chunk]:
        """Return the k chunks with the highest fused RRF score.

        Parameters
        ----------
        query : str
            Search query.
        k : int
            Number of chunks to return.

        Returns
        -------
        list[Chunk]
            Best chunks, highest score first.
        """
        n = max(k, self.n_candidates)
        scores: defaultdict[Chunk, float] = defaultdict(float)

        for retriever in self.retrievers:
            for rank, chunk in enumerate(retriever.get_best_chunk(query, n)):
                scores[chunk] += 1 / (self.rrf_k + rank + 1)

        return sorted(scores, key=scores.__getitem__, reverse=True)[:k]

    @override
    def compute(self) -> None:
        """Build the index of every retriever."""
        for retriever in self.retrievers:
            retriever.compute()
