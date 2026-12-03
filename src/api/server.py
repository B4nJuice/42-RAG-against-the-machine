"""HTTP API exposing the search and answer features of the RAG pipeline."""

from threading import Lock
from typing import TYPE_CHECKING, Annotated

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

from src.utils.defaults import DefaultLimit
from src.utils.models import ChunkData, MinimalAnswer

if TYPE_CHECKING:
    from src.cli.cli import Cli


class QueryRequest(BaseModel):
    """Body (or query string) of a search or answer request.

    Attributes
    ----------
    query : str
        Question to process; must not be empty.
    k : int or None
        Number of chunks to retrieve. Uses ``DefaultLimit.K`` when None.
    """

    query: str = Field(min_length=1)
    k: int | None = Field(default=None, ge=1)


class SearchResponse(BaseModel):
    """Response of the ``/search`` endpoint.

    Attributes
    ----------
    query : str
        Question that was searched.
    k : int
        Number of chunks requested.
    results : list[ChunkData]
        Retrieved chunks, best match first.
    """

    query: str
    k: int
    results: list[ChunkData]


def create_app(cli: "Cli") -> FastAPI:
    """Create the FastAPI application bound to a CLI instance.

    Calls to the CLI are serialized with a lock, since the indexer and the
    generator are not thread-safe.

    Parameters
    ----------
    cli : Cli
        Configured CLI used to retrieve chunks and generate answers.

    Returns
    -------
    FastAPI
        Application exposing ``/health``, ``/search`` and ``/answer``.
    """
    app = FastAPI(title="RAG API")
    lock = Lock()

    @app.get("/health")
    def health() -> dict[str, str]:
        """Report that the server is up.

        Returns
        -------
        dict[str, str]
            Always ``{"status": "ok"}``.
        """
        return {"status": "ok"}

    @app.post("/search")
    def search(req: QueryRequest) -> SearchResponse:
        """Return the top-k chunks for a query.

        Parameters
        ----------
        req : QueryRequest
            Query and optional number of chunks.

        Returns
        -------
        SearchResponse
            Query, k and the retrieved chunks.
        """
        k = req.k or DefaultLimit.K.value
        with lock:
            chunks = cli.retrieve(req.query, k)
        return SearchResponse(
            query=req.query, k=k, results=[c.chunk_data for c in chunks]
        )

    @app.post("/answer")
    def answer(req: QueryRequest) -> MinimalAnswer:
        """Retrieve chunks for a query and generate an answer.

        Parameters
        ----------
        req : QueryRequest
            Query and optional number of chunks.

        Returns
        -------
        MinimalAnswer
            Generated answer with its retrieved sources.
        """
        with lock:
            return cli.ask(req.query, req.k)

    @app.get("/search")
    def search_get(req: Annotated[QueryRequest, Query()]) -> SearchResponse:
        """Search like ``POST /search``, with query string parameters.

        Parameters
        ----------
        req : QueryRequest
            Query and optional number of chunks.

        Returns
        -------
        SearchResponse
            Query, k and the retrieved chunks.
        """
        return search(req)

    @app.get("/answer")
    def answer_get(req: Annotated[QueryRequest, Query()]) -> MinimalAnswer:
        """Answer like ``POST /answer``, with query string parameters.

        Parameters
        ----------
        req : QueryRequest
            Query and optional number of chunks.

        Returns
        -------
        MinimalAnswer
            Generated answer with its retrieved sources.
        """
        return answer(req)

    return app
