"""Command-line interface of the RAG pipeline."""

import os
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.chunking.chunk import Chunk
from src.chunking.chunker_selector import ChunkerSelector
from src.errors.rag_error import RagError
from src.generating.generate import Generator
from src.indexing.indexer import Indexer
from src.indexing.indexer_type import IndexerType
from src.utils.defaults import (
    DefaultLimit,
    DefaultModel,
    DefaultPath,
    DefaultSetting,
    FileName,
)
from src.utils.logger import Logger, LogLevel
from src.utils.models import (
    AnsweredQuestion,
    ChunkData,
    ChunkMetadata,
    IndexMetadata,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.utils.result_manager import ResultManager
from src.utils.terminal import Colors, TerminalStyler


class Cli:
    """RAG command-line interface.

    Global options can be given with any command. Models and the index are
    loaded lazily, on first use.

    Parameters
    ----------
    indexer : str, default "bm25"
        Retrieval method: ``bm25``, ``semantic`` or ``hybrid``.
    processed_dir : str, default "data/processed"
        Folder of the chunk index.
    generator_model : str, default DefaultModel.GENERATOR
        Hugging Face model used to answer.
    embedding_model : str, default DefaultModel.EMBEDDING
        Sentence-transformers model used by semantic search.
    models_dir : str or None, default None
        Folder where models are downloaded.
    device : str, default "auto"
        Device used by the models.
    max_new_tokens : int, default DefaultLimit.MAX_NEW_TOKENS
        Maximum number of generated tokens per answer.
    rephrase : bool, default True
        Append a rephrased query to the question before answering.
    force_index : bool, default False
        Rebuild the index before the first search.
    debug : bool, default False
        Show debug messages and progress bars.

    Attributes
    ----------
    indexer_type : IndexerType
        Selected retrieval method.
    processed_dir : Path
        Folder of the chunk index.
    force_index : bool
        Rebuild the index before the first search.
    generator_model : str
        Model used to answer.
    embedding_model : str
        Model used by semantic search.
    models_dir : str or None
        Folder where models are downloaded.
    device : str
        Device used by the models.
    max_new_tokens : int
        Maximum number of generated tokens per answer.
    rephrase : bool
        Append a rephrased query to the question before answering.
    _indexer : Indexer or None
        Indexer, created on first use.
    _generator : Generator or None
        Generator, created on first use.

    Raises
    ------
    RagError
        If the indexer name or ``max_new_tokens`` is invalid.
    """

    indexer_type: IndexerType
    processed_dir: Path
    force_index: bool
    generator_model: str
    embedding_model: str
    models_dir: str | None
    device: str
    max_new_tokens: int
    rephrase: bool
    _indexer: Indexer | None
    _generator: Generator | None

    def __init__(
                self,
                indexer: str = DefaultSetting.INDEXER.value,
                processed_dir: str = DefaultPath.PROCESSED_DIR.value,
                generator_model: str = DefaultModel.GENERATOR.value,
                embedding_model: str = DefaultModel.EMBEDDING.value,
                models_dir: str | None = None,
                device: str = "auto",
                max_new_tokens: int = DefaultLimit.MAX_NEW_TOKENS.value,
                rephrase: bool = True,
                force_index: bool = False,
                debug: bool = False
            ) -> None:
        """Validate and store the global options."""
        try:
            self.indexer_type = IndexerType(indexer)
        except ValueError:
            raise RagError(
                f"Unknown indexer '{indexer}', expected one of "
                f"{[t.value for t in IndexerType]}."
            )
        if debug:
            os.environ["DEBUG"] = "1"

        self.processed_dir = Path(processed_dir)
        self.generator_model = generator_model
        self.embedding_model = embedding_model
        self.models_dir = models_dir
        self.device = device
        self.max_new_tokens = self._positive_int(
            max_new_tokens, "max_new_tokens"
        )
        self.rephrase = rephrase
        self.force_index = force_index
        self._indexer = None
        self._generator = None


    @property
    def chunk_path(self) -> str:
        """str: Path of the chunk index file."""
        return str(self.processed_dir / FileName.CHUNKS.value)

    @property
    def metadata_path(self) -> str:
        """str: Path of the index metadata file."""
        return str(self.processed_dir / FileName.METADATA.value)

    @staticmethod
    def _positive_int(value: Any, name: str) -> int:
        """Check that a value is a positive integer.

        Parameters
        ----------
        value : Any
            Value to check; booleans are rejected.
        name : str
            Option name, used in the error message.

        Returns
        -------
        int
            The value, unchanged.

        Raises
        ------
        RagError
            If the value is not an integer greater than or equal to 1.
        """
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RagError(
                f"--{name} must be a positive integer, got {value!r}."
            )
        return value

    def _resolve_k(self, k: Any) -> int:
        """Return k, or the default k when None, after validation.

        Parameters
        ----------
        k : Any
            Number of chunks requested, or None.

        Returns
        -------
        int
            Valid number of chunks.

        Raises
        ------
        RagError
            If k is not a positive integer.
        """
        if k is None:
            k = DefaultLimit.K.value
        return self._positive_int(k, "k")

    @staticmethod
    def _check_query(query: Any) -> str:
        """Check that a query is a non-empty string.

        Parameters
        ----------
        query : Any
            Query to check.

        Returns
        -------
        str
            The query, unchanged.

        Raises
        ------
        RagError
            If the query is not a string or is blank.
        """
        if not isinstance(query, str) or not query.strip():
            raise RagError("Query must be a non-empty string.")
        return query

    @staticmethod
    def _output_file(save_directory: str, input_path: str) -> str:
        """Return the output path for an input file.

        Parameters
        ----------
        save_directory : str
            Output folder.
        input_path : str
            Input file whose name is reused.

        Returns
        -------
        str
            ``save_directory/<input file name>``.
        """
        return str(Path(save_directory) / Path(input_path).name)

    def _indexer_kwargs(self) -> dict[str, Any]:
        """Return the constructor arguments of the selected indexer.

        Returns
        -------
        dict[str, Any]
            Empty for BM25, embedding model options otherwise.
        """
        if self.indexer_type is IndexerType.BM25:
            return {}
        return {
            "model": self.embedding_model,
            "models_dir": self.models_dir,
            "device": self.device,
        }

    @property
    def indexer(self) -> Indexer:
        """Indexer: Loaded and computed indexer, created on first access.

        Rebuilds the index first if ``force_index`` is set.

        Raises
        ------
        RagError
            If no index file exists.
        """
        if self._indexer is None:
            if self.force_index:
                Logger.log("Indexing forced", LogLevel.DEBUG)
                self.index()
            if not Path(self.chunk_path).exists():
                raise RagError(
                    f"No index found at {self.chunk_path}, run `index` first."
                )
            self._indexer = self.indexer_type.indexer_cls.from_file(
                self.chunk_path, **self._indexer_kwargs()
            )
            self._indexer.compute()
        return self._indexer

    @property
    def generator(self) -> Generator:
        """Generator: Answer generator, loaded on first access."""
        if self._generator is None:
            self._generator = Generator(
                self.generator_model,
                models_dir=self.models_dir,
                device=self.device,
                max_new_tokens=self.max_new_tokens,
            )
        return self._generator

    def _generate(self, query: str, chunks: list[Chunk]) -> str:
        """Answer a query from chunks, rephrasing it if enabled.

        Parameters
        ----------
        query : str
            Question to answer.
        chunks : list[Chunk]
            Context chunks.

        Returns
        -------
        str
            Generated answer, stripped.
        """
        prompt = query
        if self.rephrase:
            prompt += "\n" + self.generator.rephrase(query)
        return self.generator.answer(prompt, chunks).strip()

    def _load_dataset(self, dataset_path: str) -> RagDataset:
        """Load and validate a question dataset.

        Parameters
        ----------
        dataset_path : str
            Path of the dataset JSON file.

        Returns
        -------
        RagDataset
            Parsed dataset.

        Raises
        ------
        RagError
            If the file cannot be read or does not match the schema.
        """
        try:
            dataset = RagDataset.model_validate(
                ResultManager.read_result(dataset_path)
            )
        except ValidationError as e:
            raise RagError(f"Invalid dataset {dataset_path}: {e}") from e
        Logger.log(f"Dataset at {dataset_path} parsed.", LogLevel.DEBUG)
        return dataset

    def _load_search_results(self, path: str) -> StudentSearchResults:
        """Load and validate a search results file.

        Parameters
        ----------
        path : str
            Path of the search results JSON file.

        Returns
        -------
        StudentSearchResults
            Parsed search results.

        Raises
        ------
        RagError
            If the file cannot be read or does not match the schema.
        """
        try:
            return StudentSearchResults.model_validate(
                ResultManager.read_result(path)
            )
        except ValidationError as e:
            raise RagError(f"Invalid search results {path}: {e}") from e

    @staticmethod
    @cache
    def _read_source_file(file_path: str) -> str:
        """Read a source file (cached).

        Parameters
        ----------
        file_path : str
            Path of the file.

        Returns
        -------
        str
            File content, or an empty string if it cannot be read.
        """
        try:
            with open(file_path) as f:
                return f.read()
        except OSError as e:
            Logger.log(f"Cannot read source {file_path}: {e}", LogLevel.WARN)
            return ""

    def _source_to_chunk(self, source: MinimalSource) -> Chunk:
        """Rebuild a chunk from a source location.

        Parameters
        ----------
        source : MinimalSource
            File path and character span.

        Returns
        -------
        Chunk
            Chunk with the text of the span.
        """
        content = self._read_source_file(source.file_path)[
            source.first_character_index:source.last_character_index
        ]
        return Chunk(
            source.file_path,
            content,
            source.first_character_index,
            source.last_character_index,
        )

    def _load_previous_index(
                self,
                max_chunk_size: int,
                max_chunk_overlap: int
            ) -> tuple[dict[str, str], list[Chunk]]:
        """Load the previous index for incremental indexing.

        Parameters
        ----------
        max_chunk_size : int
            Chunk size of the new index.
        max_chunk_overlap : int
            Chunk overlap of the new index.

        Returns
        -------
        tuple[dict[str, str], list[Chunk]]
            Previous file hashes by path, and previous chunks. Both are
            empty if there is no usable index or if the chunk parameters
            changed.
        """
        if not (
            Path(self.metadata_path).exists()
            and Path(self.chunk_path).exists()
        ):
            return {}, []

        try:
            metadata = IndexMetadata.model_validate(
                ResultManager.read_result(self.metadata_path)
            )
            old_chunks = [
                Chunk.from_chunk_data(ChunkData.model_validate(c))
                for c in ResultManager.read_result(self.chunk_path)
            ]
        except (ValidationError, RagError) as e:
            Logger.log(f"Previous index unreadable, full reindex ({e}).",
                       LogLevel.WARN)
            return {}, []

        if (metadata.max_chunk_size, metadata.max_chunk_overlap) != (
            max_chunk_size, max_chunk_overlap
        ):
            Logger.log("Chunk parameters changed, full reindex.")
            return {}, []

        old_hashes = {m.file_path: m.hash for m in metadata.files}
        return old_hashes, old_chunks


    def index(
                self,
                raw_dir: str = DefaultPath.RAW_DIR.value,
                max_chunk_size: int = DefaultLimit.MAX_CHUNK_SIZE.value,
                max_chunk_overlap: int = DefaultLimit.MAX_CHUNK_OVERLAP.value
            ) -> None:
        """Chunk every file of raw_dir and store the index in processed_dir.

        Only files whose hash changed since the last run are chunked again.

        Parameters
        ----------
        raw_dir : str, default "data/raw"
            Folder of the source files.
        max_chunk_size : int, default 2000
            Maximum chunk size, in characters (at most 2000).
        max_chunk_overlap : int, default 200
            Maximum overlap between chunks, in [0, max_chunk_size).

        Raises
        ------
        RagError
            If an option is invalid or raw_dir does not exist.
        """
        max_chunk_size = self._positive_int(max_chunk_size, "max_chunk_size")
        max_size = DefaultLimit.MAX_CHUNK_SIZE.value
        if max_chunk_size > max_size:
            raise RagError(
                f"--max_chunk_size must be <= {max_size}."
            )
        if (
            not isinstance(max_chunk_overlap, int)
            or not 0 <= max_chunk_overlap < max_chunk_size
        ):
            raise RagError(
                "--max_chunk_overlap must be an integer in "
                "[0, max_chunk_size)."
            )
        if not Path(raw_dir).is_dir():
            raise RagError(f"Raw directory {raw_dir} does not exist.")

        chunker_selector = ChunkerSelector(
            max_chunk_size=max_chunk_size,
            max_chunk_overlap=max_chunk_overlap
        )

        hashes: dict[str, str] = {
            path: ChunkerSelector.file_hash(path)
            for path in chunker_selector.list_files(raw_dir)
        }
        old_hashes, old_chunks = self._load_previous_index(
            max_chunk_size, max_chunk_overlap
        )

        unchanged = {
            path for path, h in hashes.items() if old_hashes.get(path) == h
        }
        changed = [path for path in hashes if path not in unchanged]

        Logger.log(
            f"{len(changed)} changed file(s), {len(unchanged)} unchanged.",
            LogLevel.DEBUG
        )

        chunks: list[Chunk] = [
            c for c in old_chunks if c.file_path in unchanged
        ] + chunker_selector.files_chunking(changed)

        Logger.log(f"Successfully chunked {len(chunks)} chunks "
                   f"from {raw_dir}.")

        ResultManager.store_result(self.chunk_path, [
            c.chunk_data.model_dump()
            for c in Logger.progress(chunks, "Formatting chunks")
        ])
        ResultManager.store_result(self.metadata_path, IndexMetadata(
            max_chunk_size=max_chunk_size,
            max_chunk_overlap=max_chunk_overlap,
            files=[
                ChunkMetadata(hash=h, file_path=path)
                for path, h in hashes.items()
            ]
        ))

        Logger.log(
            f"Ingestion complete! Indices saved under {self.processed_dir}/"
        )

    def retrieve(self, query: str, k: int | None = None) -> list[Chunk]:
        """Return the top-k chunks for a query (no display, no file).

        Parameters
        ----------
        query : str
            Search query.
        k : int or None, default None
            Number of chunks. Uses the default k when None.

        Returns
        -------
        list[Chunk]
            Best chunks, best match first.

        Raises
        ------
        RagError
            If the query or k is invalid, or no index exists.
        """
        return self.indexer.search(
            self._check_query(query), self._resolve_k(k)
        )

    def search(
                self,
                query: str,
                k: int | None = None,
                save_directory: str = DefaultPath.SEARCH_RESULTS_DIR.value
            ) -> None:
        """Search a single query, save it as StudentSearchResults.

        Parameters
        ----------
        query : str
            Search query.
        k : int or None, default None
            Number of chunks. Uses the default k when None.
        save_directory : str, default "data/output/search_results"
            Folder of the output ``query.json``.
        """
        k = self._resolve_k(k)
        chunks = self.retrieve(query, k)

        Logger.log(f"Top {len(chunks)} sources for \"{query}\" :")
        for rank, chunk in enumerate(chunks, 1):
            Logger.log(
                TerminalStyler.colored_text([Colors.BLUE], f"[{rank}] ")
                + f"{chunk.file_path} [{chunk.start_index}:{chunk.end_index}]"
            )

        output = str(Path(save_directory) / FileName.SINGLE_QUERY.value)
        ResultManager.store_result(output, StudentSearchResults(
            search_results=[MinimalSearchResults(
                question_id="None",
                question=query,
                retrieved_sources=[c.minimal_source for c in chunks]
            )],
            k=k
        ))
        Logger.log(f"Saved search results to {output}")

    def search_dataset(
                self,
                dataset_path: str = DefaultPath.DATASET.value,
                k: int | None = None,
                save_directory: str | None = None
            ) -> None:
        """Search every question of a dataset.

        Output: <save_directory>/<dataset file name>. Blank questions get
        no sources.

        Parameters
        ----------
        dataset_path : str, default DefaultPath.DATASET
            Path of the dataset to search.
        k : int or None, default None
            Number of chunks per question. Uses the default k when None.
        save_directory : str or None, default None
            Output folder. Defaults to
            data/output/search_results/<dataset parent dir>.
        """
        k = self._resolve_k(k)
        if save_directory is None:
            save_directory = str(
                Path(DefaultPath.SEARCH_RESULTS_DIR.value)
                / Path(dataset_path).parent.name
            )
        dataset = self._load_dataset(dataset_path)
        search_results = []

        for question in Logger.progress(
                    dataset.rag_questions, "Searching questions"
                ):
            chunks = (
                self.retrieve(question.question, k)
                if question.question.strip() else []
            )
            search_results.append(MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=[c.minimal_source for c in chunks]
            ))

        output = self._output_file(save_directory, dataset_path)
        ResultManager.store_result(output, StudentSearchResults(
            search_results=search_results,
            k=k
        ))
        Logger.log(f"Saved student_search_results to {output}")

    def ask(self, query: str, k: int | None = None) -> MinimalAnswer:
        """Retrieve then answer a single query (no display, no file).

        Parameters
        ----------
        query : str
            Question to answer.
        k : int or None, default None
            Number of chunks. Uses the default k when None.

        Returns
        -------
        MinimalAnswer
            Answer with its retrieved sources.
        """
        chunks = self.retrieve(query, k)
        return MinimalAnswer(
            question_id="None",
            question=query,
            retrieved_sources=[c.minimal_source for c in chunks],
            answer=self._generate(query, chunks)
        )

    def answer(
                self,
                query: str,
                k: int | None = None,
                save_directory: str = DefaultPath.ANSWER_RESULTS_DIR.value
            ) -> None:
        """Answer a single query, save it as StudentSearchResultsAndAnswer.

        Parameters
        ----------
        query : str
            Question to answer.
        k : int or None, default None
            Number of chunks. Uses the default k when None.
        save_directory : str, default "data/output/search_results_and_answer"
            Folder of the output ``query.json``.
        """
        k = self._resolve_k(k)
        answer = self.ask(query, k)

        Logger.log(f"Answer for \"{query}\":")
        Logger.log(answer.answer)

        output = str(Path(save_directory) / FileName.SINGLE_QUERY.value)
        ResultManager.store_result(output, StudentSearchResultsAndAnswer(
            search_results=[answer],
            k=k
        ))
        Logger.log(f"Saved answer to {output}")

    def answer_dataset(
                self,
                student_search_results_path: str = (
                    DefaultPath.SEARCH_RESULTS.value
                ),
                save_directory: str | None = None
            ) -> None:
        """Generate answers from a StudentSearchResults file.

        Output: <save_directory>/<results file name>, rewritten after each
        answer so that progress is kept if the run stops.

        Parameters
        ----------
        student_search_results_path : str, default DefaultPath.SEARCH_RESULTS
            Search results to answer.
        save_directory : str or None, default None
            Output folder. Defaults to
            data/output/search_results_and_answer/<results parent dir>.
        """
        if save_directory is None:
            save_directory = str(
                Path(DefaultPath.ANSWER_RESULTS_DIR.value)
                / Path(student_search_results_path).parent.name
            )
        results = self._load_search_results(student_search_results_path)
        output = self._output_file(save_directory, student_search_results_path)
        Logger.log(f"Loaded {len(results.search_results)} questions.")

        answers: list[MinimalAnswer] = []
        for result in Logger.progress(
                    results.search_results, "Answering questions"
                ):
            chunks = [
                self._source_to_chunk(s) for s in result.retrieved_sources
            ]
            answers.append(MinimalAnswer(
                question_id=result.question_id,
                question=result.question,
                retrieved_sources=result.retrieved_sources,
                answer=(
                    self._generate(result.question, chunks)
                    if result.question.strip() else ""
                )
            ))
            ResultManager.store_result(output, StudentSearchResultsAndAnswer(
                search_results=answers,
                k=results.k
            ))

        Logger.log(
            f"Processed {len(answers)} of {len(results.search_results)} "
            "questions."
        )
        Logger.log(f"Saved student_search_results_and_answer to {output}")

    @staticmethod
    def _overlaps(
                found: MinimalSource,
                expected: MinimalSource,
                min_iou: float
            ) -> bool:
        """Tell whether a retrieved source matches an expected one.

        Parameters
        ----------
        found : MinimalSource
            Retrieved source.
        expected : MinimalSource
            Ground-truth source.
        min_iou : float
            Minimum intersection over union of the two spans.

        Returns
        -------
        bool
            True if both are in the same file and their IoU is at least
            ``min_iou``.
        """
        if found.file_path != expected.file_path:
            return False
        inter = (
            min(found.last_character_index, expected.last_character_index)
            - max(found.first_character_index, expected.first_character_index)
        )
        union = (
            max(found.last_character_index, expected.last_character_index)
            - min(found.first_character_index, expected.first_character_index)
        )
        return inter > 0 and union > 0 and inter / union >= min_iou

    def evaluate(
                self,
                student_search_results_path: str = (
                    DefaultPath.SEARCH_RESULTS.value
                ),
                dataset_path: str = DefaultPath.ANSWERED_DATASET.value,
                k: int | None = None,
                max_context_length: int = DefaultLimit.MAX_CHUNK_SIZE.value,
                min_iou: float = 0.05
            ) -> None:
        """Report recall@k of search results against an answered dataset.

        A ground-truth source is found when a retrieved source is in the same
        file with an IoU >= min_iou. Recall is averaged over questions.

        Parameters
        ----------
        student_search_results_path : str, default DefaultPath.SEARCH_RESULTS
            Search results to evaluate.
        dataset_path : str, default DefaultPath.ANSWERED_DATASET
            Dataset with the expected sources.
        k : int or None, default None
            Largest k reported. Uses the k of the results when None.
        max_context_length : int, default 2000
            Sources longer than this are reported in a warning.
        min_iou : float, default 0.05
            Minimum IoU for a retrieved source to match.

        Raises
        ------
        RagError
            If a file is invalid or no question has expected sources.
        """
        results = self._load_search_results(student_search_results_path)
        dataset = self._load_dataset(dataset_path)
        max_k = results.k if k is None else self._resolve_k(k)

        too_long = [
            s for r in results.search_results for s in r.retrieved_sources
            if s.last_character_index - s.first_character_index
            > max_context_length
        ]
        if too_long:
            Logger.log(
                f"{len(too_long)} source(s) longer than {max_context_length} "
                "characters: the moulinette will reject these results.",
                LogLevel.WARN
            )

        retrieved = {
            r.question_id: r.retrieved_sources for r in results.search_results
        }
        expected = [
            q for q in dataset.rag_questions
            if isinstance(q, AnsweredQuestion) and q.sources
        ]
        if not expected:
            raise RagError(
                f"No answered question with sources in {dataset_path}."
            )

        missing = sum(q.question_id not in retrieved for q in expected)
        if missing:
            Logger.log(
                f"{missing} question(s) missing from the search results "
                "(counted as 0).", LogLevel.WARN
            )

        ks = sorted({x for x in (1, 3, 5, 10) if x <= max_k} | {max_k})
        Logger.log(f"Evaluation on {len(expected)} questions")
        line = []
        for top in ks:
            total = 0.0
            for q in expected:
                found = retrieved.get(q.question_id, [])[:top]
                total += sum(
                    any(self._overlaps(f, s, min_iou) for f in found)
                    for s in q.sources
                ) / len(q.sources)
            line.append(f"Recall@{top}: {total / len(expected):.3f}")
        Logger.log(" ".join(line))

    def api(self, host: str = "127.0.0.1", port: int = 8000) -> None:
        """Start the HTTP API.

        Parameters
        ----------
        host : str, default "127.0.0.1"
            Address to listen on.
        port : int, default 8000
            Port to listen on.
        """
        import uvicorn

        from src.api.server import create_app

        uvicorn.run(create_app(self), host=host, port=port)
