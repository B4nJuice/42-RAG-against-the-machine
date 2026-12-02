"""Default paths and settings, following the layout required by the subject."""

from enum import Enum


class FileName(Enum):
    CHUNKS = "chunks.json"
    METADATA = "chunks_metadata.json"
    SINGLE_QUERY = "query.json"
    DATASET = "dataset_docs_public.json"


class DefaultPath(Enum):
    RAW_DIR = "data/raw"
    PROCESSED_DIR = "data/processed"
    DATASETS_DIR = "data/datasets"
    SEARCH_RESULTS_DIR = "data/output/search_results"
    ANSWER_RESULTS_DIR = "data/output/search_results_and_answer"

    SCOPE = "UnansweredQuestions"
    DATASET = f"{DATASETS_DIR}/{SCOPE}/{FileName.DATASET.value}"
    ANSWERED_DATASET = (
        f"{DATASETS_DIR}/AnsweredQuestions/{FileName.DATASET.value}"
    )
    SEARCH_RESULTS = f"{SEARCH_RESULTS_DIR}/{SCOPE}/{FileName.DATASET.value}"


class DefaultModel(Enum):
    GENERATOR = "Qwen/Qwen3-0.6B"
    EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"


class DefaultLimit(Enum):
    K = 10
    MAX_CHUNK_SIZE = 2000
    MAX_CHUNK_OVERLAP = 200
    MAX_NEW_TOKENS = 256


class DefaultSetting(Enum):
    INDEXER = "bm25"
