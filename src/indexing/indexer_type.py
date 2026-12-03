"""Names of the available indexers."""

from enum import StrEnum

from src.indexing.bm25 import BM25
from src.indexing.semantic import Semantic
from src.indexing.hybrid import Hybrid
from src.indexing.indexer import Indexer


class IndexerType(StrEnum):
    """Indexer selectable from the command line.

    Attributes
    ----------
    BM25 : str
        Lexical BM25 search.
    SEMANTIC : str
        Embedding similarity search.
    HYBRID : str
        BM25 and semantic search fused with RRF.
    """

    BM25 = "bm25"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"

    @property
    def indexer_cls(self) -> type[Indexer]:
        """type[Indexer]: Indexer class matching this value."""
        match self:
            case IndexerType.BM25:
                return BM25
            case IndexerType.SEMANTIC:
                return Semantic
            case IndexerType.HYBRID:
                return Hybrid
