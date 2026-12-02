from itertools import batched
from typing import override

import torch
from sentence_transformers import SentenceTransformer
from torch import Tensor

from src.chunking.chunk import Chunk
from src.chunking.chunk_list import ChunkList
from src.indexing.indexer import Indexer
from src.utils.defaults import DefaultModel
from src.utils.logger import Logger


class Semantic(Indexer):
    """Dense retrieval: cosine similarity between sentence embeddings."""
    model: SentenceTransformer
    batch_size: int

    def __init__(
                self,
                chunks: ChunkList,
                model: str = DefaultModel.EMBEDDING.value,
                batch_size: int = 32,
                models_dir: str | None = None,
                device: str = "auto",
            ) -> None:
        super().__init__(chunks)
        Logger.hook_transformers()
        self.model = SentenceTransformer(
            model,
            cache_folder=models_dir,
            device=None if device == "auto" else device,
            model_kwargs={"torch_dtype": torch.float16}
        )
        self.batch_size = batch_size

    @override
    def get_best_chunk(self, query: str, k: int) -> list[Chunk]:
        embeddings = self.vectorize_chunks()

        query_embedding = self.model.encode(
            query,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).to(embeddings.device, embeddings.dtype)

        scores = embeddings @ query_embedding

        k = min(self.chunks.n_chunks, k)

        indices = torch.topk(scores, k).indices.tolist()

        return [self.chunks.chunks[i] for i in indices]

    @override
    def compute(self) -> None:
        self.vectorize_chunks()

    @Indexer.chunk_cache
    def vectorize_chunks(self) -> Tensor:
        chunks_contents = [c.content for c in self.chunks.chunks]

        embeddings = [
            self.model.encode(
                list(batch),
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for batch in Logger.progress(
                batched(chunks_contents, self.batch_size),
                desc="Vectorizing chunks",
                total=(
                    len(chunks_contents) + self.batch_size - 1
                ) // self.batch_size,
                leave=False,
            )
        ]

        embeddings = torch.cat(embeddings, dim=0)

        for c, t in zip(self.chunks, embeddings):
            c.set_tensor(t)

        return embeddings
