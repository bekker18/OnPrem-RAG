"""Turn text into vectors with the embedding model in Ollama."""

from itertools import batched

import httpx

from app.config import EmbeddingSettings

Vector = list[float]


class EmbeddingError(RuntimeError):
    """Ollama did not give us correct vectors."""


def check_vectors(vectors: list[Vector], expected: int, dimensions: int) -> None:
    """Stop if a vector is missing or has the wrong size."""
    if len(vectors) != expected:
        raise EmbeddingError(f"sent {expected} texts, got {len(vectors)} vectors")
    for vector in vectors:
        if len(vector) != dimensions:
            raise EmbeddingError(f"expected {dimensions} numbers, got {len(vector)}")


def embed_batch(
    client: httpx.Client, texts: list[str], settings: EmbeddingSettings
) -> list[Vector]:
    """Send one request to Ollama. Returns one vector per text, in the same order."""
    body = {"model": settings.model, "input": texts, "truncate": False}
    try:
        response = client.post("/api/embed", json=body)
    except httpx.TransportError as error:
        raise EmbeddingError(f"no answer from {client.base_url}: {error!r}") from error
    if response.is_error:
        raise EmbeddingError(f"Ollama error {response.status_code}: {response.text}")
    vectors = response.json()["embeddings"]
    check_vectors(vectors, len(texts), settings.dimensions)
    return vectors


def embed_documents(
    client: httpx.Client, texts: list[str], settings: EmbeddingSettings
) -> list[Vector]:
    """One vector per chunk text, in the same order."""
    labelled = [settings.document_prefix + text for text in texts]
    vectors: list[Vector] = []
    for batch in batched(labelled, settings.batch_size):
        vectors.extend(embed_batch(client, list(batch), settings))
    return vectors


def embed_query(
    client: httpx.Client, question: str, settings: EmbeddingSettings
) -> Vector:
    """The vector of one question."""
    return embed_batch(client, [settings.query_prefix + question], settings)[0]
