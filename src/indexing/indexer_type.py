from enum import StrEnum

from src.indexing.bm25 import BM25
from src.indexing.embedder import Embedder
from src.indexing.hybrid import Hybrid
from src.indexing.indexer import Indexer


class IndexerType(StrEnum):
    BM25 = "bm25"
    EMBEDDER = "embedder"
    HYBRID = "hybrid"

    @property
    def indexer_cls(self) -> type[Indexer]:
        match self:
            case IndexerType.BM25:
                return BM25
            case IndexerType.EMBEDDER:
                return Embedder
            case IndexerType.HYBRID:
                return Hybrid
