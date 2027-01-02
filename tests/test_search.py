"""Unit tests for app/retrieval/search.py, with Qdrant in memory."""

import json

import httpx
import pytest
from qdrant_client import QdrantClient

from app.config import EmbeddingSettings, RetrievalSettings, Settings
from app.ingest.chunk import Chunk
from app.ingest.index import save_chunks
from app.retrieval.search import find_nearest, search

SETTINGS = Settings(
    qdrant_collection="test",
    embedding=EmbeddingSettings(dimensions=2),
    retrieval=RetrievalSettings(top_k=1),
)


def make_chunk(text: str, index: int) -> Chunk:
    """A chunk where only the text and the index are interesting."""
    return Chunk(
        source="a.pdf",
        topic="hypertension",
        page=5,
        page_label="v",
        section=None,
        index=index,
        text=text,
    )


RIGHT, UP, BETWEEN = (
    make_chunk(text, index) for index, text in enumerate(["right", "up", "between"])
)


@pytest.fixture
def qdrant() -> QdrantClient:
    """Three chunks. Their vectors point right, up, and in between."""
    client = QdrantClient(":memory:")
    vectors = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    save_chunks(client, "test", [RIGHT, UP, BETWEEN], vectors, SETTINGS.embedding)
    return client


def test_best_chunk_comes_first(qdrant):
    hits = find_nearest(qdrant, "test", [1.0, 0.1], limit=3)

    assert [hit.chunk for hit in hits] == [RIGHT, BETWEEN, UP]
    assert hits[0].score > hits[1].score > hits[2].score


def test_limit_is_respected(qdrant):
    assert len(find_nearest(qdrant, "test", [1.0, 0.1], limit=2)) == 2


def test_search_uses_the_question_and_top_k(qdrant):
    def fake_ollama(request: httpx.Request) -> httpx.Response:
        [text] = json.loads(request.content)["input"]
        vector = [0.0, 1.0] if "Which way is up?" in text else [1.0, 0.0]
        return httpx.Response(200, json={"embeddings": [vector]})

    transport = httpx.MockTransport(fake_ollama)
    ollama = httpx.Client(transport=transport, base_url="http://ollama")

    [hit] = search(ollama, qdrant, "Which way is up?", SETTINGS)
    assert hit.chunk == UP
