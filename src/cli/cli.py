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

    Global options (any command): --indexer (bm25 | semantic | hybrid,
    default bm25), --processed_dir,
    --generator_model, --embedding_model, --models_dir, --device,
    --max_new_tokens, --rephrase, --force_index, --debug.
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

    # ---- helpers -----------------------------------------------------

    @property
    def chunk_path(self) -> str:
        return str(self.processed_dir / FileName.CHUNKS.value)

    @property
    def metadata_path(self) -> str:
        return str(self.processed_dir / FileName.METADATA.value)

    @staticmethod
    def _positive_int(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RagError(
                f"--{name} must be a positive integer, got {value!r}."
            )
        return value

    def _resolve_k(self, k: Any) -> int:
        if k is None:
            k = DefaultLimit.K.value
        return self._positive_int(k, "k")

    @staticmethod
    def _check_query(query: Any) -> str:
        if not isinstance(query, str) or not query.strip():
            raise RagError("Query must be a non-empty string.")
        return query

    @staticmethod
    def _output_file(save_directory: str, input_path: str) -> str:
        return str(Path(save_directory) / Path(input_path).name)

    def _indexer_kwargs(self) -> dict[str, Any]:
        if self.indexer_type is IndexerType.BM25:
            return {}
        return {
            "model": self.embedding_model,
            "models_dir": self.models_dir,
            "device": self.device,
        }

    @property
    def indexer(self) -> Indexer:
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
        if self._generator is None:
            self._generator = Generator(
                self.generator_model,
                models_dir=self.models_dir,
                device=self.device,
                max_new_tokens=self.max_new_tokens,
            )
        return self._generator

    def _generate(self, query: str, chunks: list[Chunk]) -> str:
        prompt = query
        if self.rephrase:
            prompt += "\n" + self.generator.rephrase(query)
        return self.generator.answer(prompt, chunks).strip()

    def _load_dataset(self, dataset_path: str) -> RagDataset:
        try:
            dataset = RagDataset.model_validate(
                ResultManager.read_result(dataset_path)
            )
        except ValidationError as e:
            raise RagError(f"Invalid dataset {dataset_path}: {e}") from e
        Logger.log(f"Dataset at {dataset_path} parsed.", LogLevel.DEBUG)
        return dataset

    def _load_search_results(self, path: str) -> StudentSearchResults:
        try:
            return StudentSearchResults.model_validate(
                ResultManager.read_result(path)
            )
        except ValidationError as e:
            raise RagError(f"Invalid search results {path}: {e}") from e

    @staticmethod
    @cache
    def _read_source_file(file_path: str) -> str:
        try:
            with open(file_path) as f:
                return f.read()
        except OSError as e:
            Logger.log(f"Cannot read source {file_path}: {e}", LogLevel.WARN)
            return ""

    def _source_to_chunk(self, source: MinimalSource) -> Chunk:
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

    # ---- commands ----------------------------------------------------

    def index(
                self,
                raw_dir: str = DefaultPath.RAW_DIR.value,
                max_chunk_size: int = DefaultLimit.MAX_CHUNK_SIZE.value,
                max_chunk_overlap: int = DefaultLimit.MAX_CHUNK_OVERLAP.value
            ) -> None:
        """Chunk every file of raw_dir and store the index in processed_dir."""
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
        """Return the top-k chunks for a query (no display, no file)."""
        return self.indexer.search(
            self._check_query(query), self._resolve_k(k)
        )

    def search(
                self,
                query: str,
                k: int | None = None,
                save_directory: str = DefaultPath.SEARCH_RESULTS_DIR.value
            ) -> None:
        """Search a single query, save it as StudentSearchResults."""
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

        Output: <save_directory>/<dataset file name>. save_directory defaults
        to data/output/search_results/<dataset parent dir>.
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
        """Retrieve then answer a single query (no display, no file)."""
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
        """Answer a single query, save it as StudentSearchResultsAndAnswer."""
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

        Output: <save_directory>/<results file name>. save_directory defaults
        to data/output/search_results_and_answer/<results parent dir>.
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

    def serve(self, host: str = "127.0.0.1", port: int = 8000) -> None:
        """Start the HTTP API."""
        import uvicorn

        from src.api.server import create_app

        uvicorn.run(create_app(self), host=host, port=port)
