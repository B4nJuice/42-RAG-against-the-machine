import os
from pathlib import Path
from typing import Any

from src.chunking.chunk import Chunk
from src.chunking.chunker_selector import ChunkerSelector
from src.generating.generate import Generator
from src.indexing.indexer import Indexer
from src.indexing.indexer_type import IndexerType
from src.utils.logger import Logger, LogLevel
from src.utils.models import (
    ChunkData,
    ChunkMetadata,
    IndexMetadata,
    MinimalAnswer,
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.utils.result_manager import ResultManager


class Cli:
    indexer_type: IndexerType
    chunk_path: str
    metadata_path: str
    k: int
    force_index: bool
    generator_model: str
    _indexer: Indexer | None
    _generator: Generator | None

    def __init__(
                self,
                indexer: str = "bm25",
                chunk_path: str = "data/processed/chunks.json",
                metadata_path: str = "data/processed/chunks_metadata.json",
                k: int = 10,
                force_index: bool = False,
                generator_model: str = "Qwen/Qwen3-0.6B",
                debug: bool = False
            ) -> None:
        try:
            self.indexer_type = IndexerType(indexer)
        except ValueError:
            raise ValueError(
                f"Unknown indexer '{indexer}', expected one of "
                f"{[t.value for t in IndexerType]}."
            )
        if debug:
            os.environ["DEBUG"] = "1"

        self.chunk_path = chunk_path
        self.metadata_path = metadata_path
        self.k = k
        self.force_index = force_index
        self.generator_model = generator_model
        self._indexer = None
        self._generator = None

    @property
    def indexer(self) -> Indexer:
        if self._indexer is None:
            if self.force_index:
                Logger.log("Indexing forced", LogLevel.DEBUG)
                self.index()
            self._indexer = self.indexer_type.indexer_cls.from_file(
                self.chunk_path
            )
            self._indexer.compute()
        return self._indexer

    @property
    def generator(self) -> Generator:
        if self._generator is None:
            self._generator = Generator(self.generator_model)
        return self._generator

    def _rephrase(self, query: str) -> str:
        return query + "\n" + self.generator.rephrase(query)

    def _load_dataset(self, dataset_path: str) -> RagDataset:
        dataset = RagDataset.model_validate(
            ResultManager.read_result(dataset_path)
        )
        Logger.log(f"Dataset at {dataset_path} parsed.", LogLevel.DEBUG)
        return dataset

    def _load_previous_index(
                self,
                max_chunk_size: int,
                max_chunk_overlap: int
            ) -> tuple[dict[str, str], list[Chunk]]:
        if not (
            Path(self.metadata_path).exists() and Path(self.chunk_path).exists()
        ):
            return {}, []

        metadata = IndexMetadata.model_validate(
            ResultManager.read_result(self.metadata_path)
        )

        if (metadata.max_chunk_size, metadata.max_chunk_overlap) != (
            max_chunk_size, max_chunk_overlap
        ):
            Logger.log("Chunk parameters changed, full reindex.")
            return {}, []

        old_hashes = {m.file_path: m.hash for m in metadata.files}
        old_chunks = [
            Chunk.from_chunk_data(ChunkData.model_validate(c))
            for c in ResultManager.read_result(self.chunk_path)
        ]
        return old_hashes, old_chunks

    def index(
                self,
                input_path: str = "data/raw/",
                max_chunk_size: int = 2000,
                max_chunk_overlap: int = 200
            ) -> None:
        try:
            chunker_selector: ChunkerSelector = ChunkerSelector(
                    max_chunk_size=max_chunk_size,
                    max_chunk_overlap=max_chunk_overlap
                )

            Logger.log("chunker selector initialized.", LogLevel.DEBUG)

            hashes: dict[str, str] = {
                path: ChunkerSelector.file_hash(path)
                for path in chunker_selector.list_files(input_path)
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

            Logger.log(
                    f"Successfully chunked {len(chunks)} chunks from {input_path}."
                )

            formatted_chunks: list[dict[str, Any]] = [
                c.chunk_data.model_dump()
                for c in Logger.progress(chunks, "Formatting chunks")
            ]

            ResultManager.store_result(self.chunk_path, formatted_chunks)

            Logger.log(f"Chunks writted in {self.chunk_path}.", LogLevel.DEBUG)

            ResultManager.store_result(self.metadata_path, IndexMetadata(
                max_chunk_size=max_chunk_size,
                max_chunk_overlap=max_chunk_overlap,
                files=[
                    ChunkMetadata(hash=h, file_path=path)
                    for path, h in hashes.items()
                ]
            ))

            Logger.log(
                f"Metadata writted in {self.metadata_path}.", LogLevel.DEBUG
            )

        except Exception as e:
            Logger.log(e, LogLevel.ERROR)

    def search(
                self,
                query: str,
                output_path: str = "data/processed/search_results.json",
                no_output: bool = False,
                k: int | None = None
            ) -> list[Chunk]:
        return self.indexer.search(
            query, k=k or self.k, output_path=output_path, no_output=no_output
        )

    def search_dataset(
                self,
                dataset_path: str =\
                "data/public/UnansweredQuestions/dataset_docs_public.json",
                output_path: str = "data/processed/search_results.json"
            ) -> None:
        dataset = self._load_dataset(dataset_path)
        search_results = []

        for question in Logger.progress(
                    dataset.rag_questions, "Searching questions"
                ):
            chunks = self.search(question.question, no_output=True)

            search_results.append(MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=[c.minimal_source for c in chunks]
            ))

        ResultManager.store_result(output_path, StudentSearchResults(
                search_results=search_results,
                k=self.k
            )
        )

    def answer(
                self,
                query: str,
                output_path: str = "data/processed/answer_results.json",
                no_output: bool = False,
                k: int | None = None
            ) -> MinimalAnswer:
        chunks: list[Chunk] = self.search(query, no_output=True, k=k)

        answer_str = self.generator.answer(
                        self._rephrase(query),
                        chunks
                    ).strip()

        answer = MinimalAnswer(
            question=query,
            question_id="None",
            retrieved_sources=[c.minimal_source for c in chunks],
            answer=answer_str
        )

        if no_output:
            return answer

        Logger.log(f"Answer for \"{query}\":")
        Logger.log(answer_str)

        ResultManager.store_result(output_path, StudentSearchResultsAndAnswer(
                search_results=[answer],
                k=k or self.k
            )
        )

        return answer

    def answer_dataset(
                self,
                dataset_path: str =\
                "data/public/UnansweredQuestions/dataset_docs_public.json",
                output_path: str = "data/processed/answer_results.json"
            ) -> None:
        dataset = self._load_dataset(dataset_path)
        answers = []

        for question in Logger.progress(
                    dataset.rag_questions, "Answering questions"
                ):
            chunks = self.search(question.question, no_output=True)
            answers.append(MinimalAnswer(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=[c.minimal_source for c in chunks],
                answer=self.generator.answer(
                    self._rephrase(question.question),
                    chunks
                ).strip()
            ))

            ResultManager.store_result(
                output_path,
                StudentSearchResultsAndAnswer(
                    search_results=answers,
                    k=self.k
                )
            )

    def serve(self, host: str = "127.0.0.1", port: int = 8000) -> None:
        import uvicorn

        from src.api.server import create_app

        uvicorn.run(create_app(self), host=host, port=port)
