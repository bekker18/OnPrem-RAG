"""Unit tests for app/ingest/index.py, with Qdrant in memory."""

from dataclasses import replace

import pytest
from qdrant_client import QdrantClient

from app.config import EmbeddingSettings
from app.ingest.chunk import Chunk
from app.ingest.index import IndexingError, point_id, save_chunks

NAME = "test"
SETTINGS = EmbeddingSettings(model="model-a", dimensions=2)

FIRST = Chunk(
    source="a.pdf",
    topic="hypertension",
    page=5,
    page_label="v",
    section="Intro",
    index=0,
    text="first",
)
SECOND = replace(FIRST, index=1, text="second")
OTHER_FILE = replace(FIRST, source="b.pdf", text="other")


@pytest.fixture
def client() -> QdrantClient:
    """A new, empty Qdrant for every test."""
    return QdrantClient(":memory:")


def save(client: QdrantClient, chunks: list[Chunk], settings=SETTINGS) -> None:
    """Save chunks with simple vectors. The tests here don't search."""
    save_chunks(client, NAME, chunks, [[1.0, 0.0] for _ in chunks], settings)


def saved_texts(client: QdrantClient) -> list[str]:
    """The texts of all points in the collection, sorted."""
    points, _ = client.scroll(NAME)
    return sorted(point.payload["text"] for point in points if point.payload)


def test_id_depends_on_the_place_and_not_on_the_text():
    assert point_id(FIRST) == point_id(replace(FIRST, text="new text"))


@pytest.mark.parametrize("change", [{"source": "b.pdf"}, {"page": 6}, {"index": 1}])
def test_another_place_gives_another_id(change):
    assert point_id(FIRST) != point_id(replace(FIRST, **change))


def test_payload_has_everything_from_the_chunk(client):
    save(client, [FIRST])

    [point] = client.retrieve(NAME, [point_id(FIRST)])
    assert Chunk(**point.payload) == FIRST


def test_second_run_makes_no_duplicates(client):
    save(client, [FIRST, SECOND])
    save(client, [FIRST, SECOND])

    assert saved_texts(client) == ["first", "second"]


def test_changed_text_is_overwritten(client):
    save(client, [FIRST])
    save(client, [replace(FIRST, text="new text")])

    assert saved_texts(client) == ["new text"]


def test_chunks_of_a_removed_file_are_deleted(client):
    save(client, [FIRST, SECOND, OTHER_FILE])
    save(client, [FIRST, SECOND])

    assert saved_texts(client) == ["first", "second"]


def test_no_chunks_is_an_error_and_deletes_nothing(client):
    save(client, [FIRST])

    with pytest.raises(IndexingError, match="no chunks"):
        save(client, [])
    assert saved_texts(client) == ["first"]


def test_another_model_is_refused_and_changes_nothing(client):
    save(client, [FIRST])

    with pytest.raises(IndexingError, match="model-b"):
        save(client, [SECOND], SETTINGS.model_copy(update={"model": "model-b"}))
    assert saved_texts(client) == ["first"]
