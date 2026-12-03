"""Ordered, hashable collection of chunks."""

from collections.abc import Iterator

from src.chunking.chunk import Chunk
from src.utils.logger import Logger
from src.utils.models import ChunkData
from src.utils.result_manager import ResultManager


class ChunkList:
    """Collection of chunks sorted by content length.

    Parameters
    ----------
    chunks : list[Chunk]
        Chunks to store. The list is sorted in place.

    Attributes
    ----------
    chunks : list[Chunk]
        Chunks, sorted by increasing content length.
    n_chunks : int
        Number of chunks.
    key : int
        Hash of the chunks, used as a cache key by the indexers.
    """

    chunks: list[Chunk]
    n_chunks: int
    key: int

    def __init__(self, chunks: list[Chunk]) -> None:
        """Sort the chunks and compute their cache key."""
        self.chunks = chunks
        self.n_chunks = len(chunks)
        self.chunks.sort(key=lambda c: len(c.content))
        self.key = hash(tuple(self.chunks))

    def __iter__(self) -> Iterator[Chunk]:
        """Iterate over the chunks.

        Yields
        ------
        Chunk
            Each chunk, in sorted order.
        """
        yield from self.chunks

    def get_key(self) -> int:
        """Return the cache key of the collection.

        Returns
        -------
        int
            Hash of the chunks.
        """
        return self.key

    @classmethod
    def from_file(cls, chunk_path: str) -> 'ChunkList':
        """Load chunks from a JSON file written by the ``index`` command.

        Parameters
        ----------
        chunk_path : str
            Path to the JSON list of serialized ``ChunkData``.

        Returns
        -------
        ChunkList
            The loaded chunks.

        Raises
        ------
        RagError
            If the file cannot be read or is not valid JSON.
        """
        return cls(chunks=[
            Chunk.from_chunk_data(ChunkData.model_validate(chunk))
            for chunk in Logger.progress(
                ResultManager.read_result(chunk_path), "Loading chunks"
            )
        ])
