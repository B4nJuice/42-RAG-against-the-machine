import hashlib
from os import path, walk
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters.base import Language

from src.utils.logger import Logger

from .chunk import Chunk

LANGUAGE_PARAMS = {
    Language.PYTHON: {"chunk_size": 2000, "chunk_overlap": 200},
    Language.CPP: {"chunk_size": 2000, "chunk_overlap": 200},
    Language.JAVA: {"chunk_size": 2000, "chunk_overlap": 200},
    Language.PHP: {"chunk_size": 2000, "chunk_overlap": 200},
    Language.MARKDOWN: {"chunk_size": 2000, "chunk_overlap": 200},
    Language.HTML: {"chunk_size": 2000, "chunk_overlap": 200},
    Language.C: {"chunk_size": 2000, "chunk_overlap": 200},
    "default": {"chunk_size": 2000, "chunk_overlap": 200}
}

LANGUAGE_TRANSLATION = {
    "txt" : "default",
    "py" : Language.PYTHON,
    "cpp" : Language.CPP,
    "java" : Language.JAVA,
    "php" : Language.PHP,
    "md" : Language.MARKDOWN,
    "html" : Language.HTML,
    "c" : Language.C
}

class ChunkerSelector:
    chunkers: dict[Language | str, RecursiveCharacterTextSplitter]

    def __init__(self,
            max_chunk_size: int = 2000,
            max_chunk_overlap: int = 200
        ):
        self.chunkers = {}
        for k, v in LANGUAGE_PARAMS.items():
            v["chunk_size"] = min(v["chunk_size"], max_chunk_size)
            v["chunk_overlap"] = min(v["chunk_overlap"], max_chunk_overlap)

    @staticmethod
    def get_suffix(file_name: str) -> str:
        return file_name.split(".")[-1]

    def get_language(self, file_path: str) -> Language | str:
        file_suffix: str = self.get_suffix(file_path)
        language : Language | str = LANGUAGE_TRANSLATION.get(
                file_suffix,
                "default"
            )
        return language

    def get_or_create_chunker(
                self,
                file_path: str
            ) -> RecursiveCharacterTextSplitter:
        language: Language | str = self.get_language(file_path)

        if language in self.chunkers:
            return self.chunkers[language]

        language_params: dict[str, Any] = LANGUAGE_PARAMS.get(
                language,
                LANGUAGE_PARAMS["default"]
            )

        if isinstance(language, str):
            chunker = RecursiveCharacterTextSplitter(
                    **language_params,
                    add_start_index=True
                )
        else:
            chunker = RecursiveCharacterTextSplitter.from_language(
                    language, **language_params, add_start_index=True
                )
            if chunker is None:
                raise RuntimeError(f"Unable to create a chunker for {language}")

        self.chunkers.update({language: chunker})

        return chunker

    def split_text(self, file_path: str) -> list[Chunk]:
        chunker: RecursiveCharacterTextSplitter = self.get_or_create_chunker(
                file_path
            )

        with open(file_path) as f:
            file_content = f.read()
            documents: list[Document] = chunker.create_documents([file_content])

        chunks: list[Chunk] = []

        for doc in documents:
            start_index = doc.metadata.get("start_index", 0)
            end_index = start_index + len(doc.page_content)
            chunk = Chunk(file_path, doc.page_content, start_index, end_index)
            chunks.append(chunk)

        return chunks

    @staticmethod
    def file_hash(file_path: str) -> str:
        with open(file_path, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    def list_files(self, folder_path: str) -> list[str]:
        return [
            path.relpath(path.join(dirpath, file_name))
            for (dirpath, _, filenames) in walk(folder_path)
            for file_name in filenames
            if self.get_suffix(file_name) in LANGUAGE_TRANSLATION
        ]

    def files_chunking(self, file_paths: list[str]) -> list[Chunk]:
        chunks: list[Chunk] = []

        for file_path in Logger.progress(file_paths, "Chunking files"):
            chunks += self.split_text(file_path)

        return chunks

    def folder_chunking(self, folder_path: str) -> list[Chunk]:
        return self.files_chunking(self.list_files(folder_path))
