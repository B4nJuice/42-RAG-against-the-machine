"""Default paths and settings, following the layout required by the subject."""

from enum import Enum


class FileName(Enum):
    """Names of the files written and read by the pipeline.

    Attributes
    ----------
    CHUNKS : str
        Chunk index file.
    METADATA : str
        Index metadata (chunk parameters and file hashes).
    SINGLE_QUERY : str
        Output of single-query commands.
    DATASET : str
        Question dataset file.
    """

    CHUNKS = "chunks.json"
    METADATA = "chunks_metadata.json"
    SINGLE_QUERY = "query.json"
    DATASET = "dataset_docs_public.json"


class DefaultPath(Enum):
    """Default input and output paths.

    Attributes
    ----------
    RAW_DIR : str
        Source files to index.
    PROCESSED_DIR : str
        Folder of the chunk index.
    DATASETS_DIR : str
        Folder of the question datasets.
    SEARCH_RESULTS_DIR : str
        Output folder of the search commands.
    ANSWER_RESULTS_DIR : str
        Output folder of the answer commands.
    SCOPE : str
        Default dataset subfolder.
    DATASET : str
        Default dataset of unanswered questions.
    ANSWERED_DATASET : str
        Default dataset of answered questions, used for evaluation.
    SEARCH_RESULTS : str
        Default search results file.
    """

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
    """Default Hugging Face models.

    Attributes
    ----------
    GENERATOR : str
        Causal language model used to answer.
    EMBEDDING : str
        Sentence-transformers model used by semantic search.
    """

    GENERATOR = "Qwen/Qwen3-0.6B"
    EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"


class DefaultLimit(Enum):
    """Default numeric limits.

    Attributes
    ----------
    K : int
        Number of chunks retrieved per query.
    MAX_CHUNK_SIZE : int
        Maximum chunk size, in characters.
    MAX_CHUNK_OVERLAP : int
        Maximum overlap between chunks, in characters.
    MAX_NEW_TOKENS : int
        Maximum number of generated tokens per answer.
    """

    K = 10
    MAX_CHUNK_SIZE = 2000
    MAX_CHUNK_OVERLAP = 200
    MAX_NEW_TOKENS = 256


class DefaultSetting(Enum):
    """Other default settings.

    Attributes
    ----------
    INDEXER : str
        Indexer used when none is given.
    """

    INDEXER = "bm25"
