"""Lexical retrieval with a BM25 variant."""

from collections import Counter
from math import log
from typing import override

import numpy as np

from src.chunking.chunk import Chunk
from src.chunking.chunk_list import ChunkList
from src.indexing.indexer import Indexer
from src.utils.logger import Logger


class BM25(Indexer):
    """BM25+ indexer with a boost for long tokens.

    The score of a chunk for a query is the sum, over the query tokens, of
    ``idf * boost * (tf * (k + 1) / (tf + k * norm) + delta)``, where
    ``norm = 1 - b + b * len / avg_len`` and
    ``boost = 1 + length_boost * log(len(token) + 1)``.

    Parameters
    ----------
    chunks : ChunkList
        Chunks to index.
    k : float, default 4.01
        Term frequency saturation.
    b : float, default 1.04
        Strength of the length normalization.
    length_boost : float, default 1.13
        Weight of the token length boost.
    delta : float, default 1.90
        Constant added to the term frequency score of matching chunks.

    Attributes
    ----------
    k, b, length_boost, delta : float
        Scoring parameters, see above.
    global_df : Counter[str]
        Number of chunks containing each token.
    stats_cache : dict[int, bool]
        Chunk list keys whose statistics are already computed.
    avg_len : float
        Average chunk length, in characters.
    n_chunks : int
        Number of indexed chunks.
    inverted_index : dict[str, list[tuple[int, int]]]
        For each token, ``(chunk index, term frequency)`` pairs.
    compared_lens : np.ndarray
        ``k * norm`` for each chunk.
    token_boost : dict[str, float]
        Length boost of each token.
    """

    k: float
    b: float
    length_boost: float
    delta: float
    global_df: Counter[str]
    stats_cache: dict[int, bool]
    avg_len: float
    n_chunks: int
    inverted_index: dict[str, list[tuple[int, int]]]
    compared_lens: np.ndarray
    token_boost: dict[str, float]

    def __init__(
                self,
                chunks: ChunkList,
                k: float = 4.010383234286844,
                b: float = 1.0369931309706628,
                length_boost: float = 1.1320289207185752,
                delta: float = 1.8962564644430193
            ) -> None:
        """Store the parameters; statistics are built by ``compute``."""
        super().__init__(chunks)
        self.global_df = Counter()

        self.stats_cache = {}

        self.k = k
        self.b = b
        self.length_boost = length_boost
        self.delta = delta

        self.avg_len = 1.0
        self.n_chunks = len(chunks.chunks)

        self.inverted_index = {}

        self.compared_lens = np.empty(
            self.n_chunks,
            dtype=np.float32,
        )

        self.token_boost = {}

    @override
    def get_best_chunk(self, query: str, k: int) -> list[Chunk]:
        """Return the k chunks with the highest BM25 score.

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
        tokens = set(Chunk.tokenize(query))

        scores = np.zeros(
            self.n_chunks,
            dtype=np.float32,
        )

        for token in tokens:
            postings = self.inverted_index.get(token)

            if not postings:
                continue

            idf = self.compute_idf(token)
            boost = self.token_boost[token]

            for chunk_index, tf in postings:
                compared_len = self.compared_lens[
                    chunk_index
                ]

                tf_score = tf * (self.k + 1) / (
                    tf + compared_len
                ) + self.delta

                tf_score *= boost

                scores[chunk_index] += tf_score * idf

        k = min(self.n_chunks, k)

        indices = np.argpartition(
            scores,
            -k,
        )[-k:]

        indices = indices[
            np.argsort(scores[indices])[::-1]
        ]

        return [self.chunks.chunks[i] for i in indices]

    @override
    def compute(self) -> None:
        """Build the index statistics."""
        self.compute_stats()

    def compute_stats(self) -> None:
        """Build the inverted index, document frequencies and lengths.

        Does nothing if the statistics of this chunk list are already
        computed.
        """
        total_len = 0

        if self.stats_cache.get(self.chunks.get_key()):
            return

        for i, chunk in enumerate(Logger.progress(
                    self.chunks.chunks, "Computing BM25 stats", leave=False
                )):
            self.global_df.update(chunk.df.keys())
            total_len += chunk.len

            for token, tf in chunk.df.items():
                self.inverted_index.setdefault(
                    token,
                    [],
                ).append((i, tf))

        self.avg_len = total_len / self.n_chunks

        self._compute_parameter_stats()

        self.stats_cache[self.chunks.get_key()] = True

    def _compute_parameter_stats(self) -> None:
        """Precompute the length normalization and the token boosts."""
        lengths = np.array(
            [chunk.len for chunk in self.chunks.chunks],
            dtype=np.float32,
        )

        self.compared_lens = (
            self.k
            * (
                1
                - self.b
                + self.b * lengths / self.avg_len
            )
        )

        self.token_boost = {
            token: 1 + self.length_boost * log(len(token) + 1)
            for token in self.global_df
        }

    def compute_idf(self, token: str) -> float:
        """Compute the inverse document frequency of a token.

        Parameters
        ----------
        token : str
            Token to weigh.

        Returns
        -------
        float
            ``log((N - n + 0.5) / (n + 0.5))``, where N is the number of
            chunks and n the number of chunks containing the token.
        """
        n_token = self.global_df.get(token, 0)

        return log(
            (self.n_chunks - n_token + 0.5)
            / (n_token + 0.5)
        )
