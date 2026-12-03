"""Pydantic models of the files and API payloads, and their JSON encoder."""

import json
import uuid
from typing import Any, override

from pydantic import BaseModel, Field


class RagEncoder(json.JSONEncoder):
    """JSON encoder that also serializes pydantic models."""

    @override
    def default(self, obj: Any) -> Any:
        """Serialize pydantic models, defer the rest to the base class.

        Parameters
        ----------
        obj : Any
            Object that the standard encoder cannot serialize.

        Returns
        -------
        Any
            JSON-compatible representation of ``obj``.

        Raises
        ------
        TypeError
            If ``obj`` is neither a pydantic model nor serializable.
        """
        if isinstance(obj, BaseModel):
            return obj.model_dump(mode="json")
        return super().default(obj)


class MinimalSource(BaseModel):
    """Location of a text span in a source file.

    Attributes
    ----------
    file_path : str
        Path of the file.
    first_character_index : int
        Index of the first character of the span.
    last_character_index : int
        Index just past the last character of the span.
    """

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Question of a dataset.

    Attributes
    ----------
    question_id : str
        Unique identifier; a random UUID by default.
    question : str
        Text of the question.
    """

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class MinimalSearchResults(BaseModel):
    """Sources retrieved for one question.

    Attributes
    ----------
    question_id : str
        Identifier of the question.
    question : str
        Text of the question.
    retrieved_sources : list[MinimalSource]
        Retrieved sources, best match first.
    """

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class AnsweredQuestion(UnansweredQuestion):
    """Question with its expected sources and answer.

    Attributes
    ----------
    sources : list[MinimalSource]
        Ground-truth sources.
    answer : str
        Expected answer.
    """

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Dataset of questions.

    Attributes
    ----------
    rag_questions : list[AnsweredQuestion | UnansweredQuestion]
        Questions, with or without expected answers.
    """

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalAnswer(MinimalSearchResults):
    """Search results of a question with the generated answer.

    Attributes
    ----------
    answer : str
        Generated answer.
    """

    answer: str


class StudentSearchResults(BaseModel):
    """Search results of a set of questions.

    Attributes
    ----------
    search_results : list[MinimalSearchResults]
        Results, one per question.
    k : int
        Number of sources retrieved per question.
    """

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Search results and answers of a set of questions.

    Attributes
    ----------
    search_results : list[MinimalAnswer]
        Results and answers, one per question.
    k : int
        Number of sources retrieved per question.
    """

    search_results: list[MinimalAnswer]
    k: int


class ChunkData(BaseModel):
    """Serialized chunk, as stored in the index file.

    Attributes
    ----------
    content : str
        Text of the chunk.
    metadata : MinimalSource
        Location of the chunk in its file.
    """

    content: str
    metadata: MinimalSource


class ChunkMetadata(BaseModel):
    """Hash of an indexed file, used for incremental indexing.

    Attributes
    ----------
    hash : str
        SHA-256 digest of the file.
    file_path : str
        Path of the file.
    """

    hash: str
    file_path: str


class IndexMetadata(BaseModel):
    """Parameters and file hashes of an index.

    Attributes
    ----------
    max_chunk_size : int
        Maximum chunk size used to build the index.
    max_chunk_overlap : int
        Maximum chunk overlap used to build the index.
    files : list[ChunkMetadata]
        Indexed files and their hashes.
    """

    max_chunk_size: int
    max_chunk_overlap: int
    files: list[ChunkMetadata]
