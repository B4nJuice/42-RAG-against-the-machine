from threading import Lock
from typing import TYPE_CHECKING, Annotated

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

from src.utils.defaults import DefaultLimit
from src.utils.models import ChunkData, MinimalAnswer

if TYPE_CHECKING:
    from src.cli.cli import Cli


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int | None = Field(default=None, ge=1)


class SearchResponse(BaseModel):
    query: str
    k: int
    results: list[ChunkData]


def create_app(cli: "Cli") -> FastAPI:
    app = FastAPI(title="RAG API")
    lock = Lock()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/search")
    def search(req: QueryRequest) -> SearchResponse:
        k = req.k or DefaultLimit.K.value
        with lock:
            chunks = cli.retrieve(req.query, k)
        return SearchResponse(
            query=req.query, k=k, results=[c.chunk_data for c in chunks]
        )

    @app.post("/answer")
    def answer(req: QueryRequest) -> MinimalAnswer:
        with lock:
            return cli.ask(req.query, req.k)

    @app.get("/search")
    def search_get(req: Annotated[QueryRequest, Query()]) -> SearchResponse:
        return search(req)

    @app.get("/answer")
    def answer_get(req: Annotated[QueryRequest, Query()]) -> MinimalAnswer:
        return answer(req)

    return app
