"""Unit tests for app/llm/embed.py, with a fake Ollama."""

import json
from collections.abc import Callable

import httpx
import pytest

from app.config import EmbeddingSettings
from app.llm.embed import EmbeddingError, embed_documents, embed_query

# Small numbers, so the tests are easy to read: 2 texts per batch, 2 numbers per vector
SETTINGS = EmbeddingSettings(
    batch_size=2, dimensions=2, document_prefix="doc: ", query_prefix="query: "
)


def make_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    """A client that calls `handler` instead of the real Ollama."""
    transport = httpx.MockTransport(handler)
    return httpx.Client(transport=transport, base_url="http://ollama")


def fake_ollama(request: httpx.Request) -> httpx.Response:
    """The first number of each vector is the length of the text."""
    texts = json.loads(request.content)["input"]
    return httpx.Response(200, json={"embeddings": [[len(t), 0] for t in texts]})


def test_vectors_keep_the_order_of_the_texts():
    vectors = embed_documents(make_client(fake_ollama), ["a", "bbb", "cc"], SETTINGS)

    # "doc: " has 5 characters, so the lengths are 5+1, 5+3 and 5+2.
    assert vectors == [
        [6, 0],
        [8, 0],
        [7, 0],
    ]


def test_texts_are_labelled_and_sent_in_batches():
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return fake_ollama(request)

    embed_documents(make_client(handler), ["a", "b", "c"], SETTINGS)

    assert [body["input"] for body in bodies] == [["doc: a", "doc: b"], ["doc: c"]]
    assert all(body["truncate"] is False for body in bodies)


def test_question_gets_the_query_label():
    vector = embed_query(make_client(fake_ollama), "a", SETTINGS)

    assert vector == [len("query: a"), 0]


def test_no_texts_give_no_vectors():
    assert embed_documents(make_client(fake_ollama), [], SETTINGS) == []


def test_ollama_error_message_is_shown():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"})

    with pytest.raises(EmbeddingError, match="404.*model not found"):
        embed_documents(make_client(handler), ["a"], SETTINGS)


def test_no_connection_gives_a_clear_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(EmbeddingError, match="no answer from http://ollama"):
        embed_documents(make_client(handler), ["a"], SETTINGS)


@pytest.mark.parametrize(
    ("embeddings", "message"),
    [
        ([[1, 2]], "sent 2 texts, got 1 vectors"),
        ([[1, 2], [1, 2, 3]], "expected 2 numbers, got 3"),
    ],
    ids=["missing-vector", "wrong-size"],
)
def test_wrong_vectors_are_rejected(embeddings, message):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": embeddings})

    with pytest.raises(EmbeddingError, match=message):
        embed_documents(make_client(handler), ["a", "b"], SETTINGS)
