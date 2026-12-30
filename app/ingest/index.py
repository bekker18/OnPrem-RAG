"""Read, cut and embed all documents, and save them in Qdrant.

Run `python -m app.ingest.index`. It is safe to run it again.
"""

import logging
import uuid
from dataclasses import asdict

import httpx
from qdrant_client import QdrantClient, models

from app.config import EmbeddingSettings, IngestSettings, get_settings
from app.ingest.chunk import Chunk, chunk_page, load_token_counter
from app.ingest.parse import iter_documents, parse_pdf
from app.llm.embed import Vector, embed_documents


class IndexingError(RuntimeError):
    """Saving would damage the collection, so we stopped."""


def collect_chunks(settings: IngestSettings) -> list[Chunk]:
    """All chunks of all documents."""
    count = load_token_counter(settings.tokenizer_file)
    chunks: list[Chunk] = []
    for path, topic in iter_documents(settings):
        for record in parse_pdf(path, topic, settings):
            chunks.extend(
                chunk_page(
                    record, count, settings.chunk_tokens, settings.chunk_overlap_tokens
                )
            )
    return chunks


def point_id(chunk: Chunk) -> str:
    """The ID of a chunk. The same place in the same file always gives the same ID."""
    name = f"{chunk.source}|{chunk.page}|{chunk.index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, name))


def make_points(chunks: list[Chunk], vectors: list[Vector]) -> list[models.PointStruct]:
    """One point per chunk: ID, vector and payload."""
    return [
        models.PointStruct(id=point_id(chunk), vector=vector, payload=asdict(chunk))
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]


def prepare_collection(
    client: QdrantClient, name: str, embedding: EmbeddingSettings
) -> None:
    """Create the collection. If it exists, check that it uses the same model."""
    expected = {"model": embedding.model, "dimensions": embedding.dimensions}
    if not client.collection_exists(name):
        client.create_collection(
            name,
            vectors_config=models.VectorParams(
                size=embedding.dimensions, distance=models.Distance.COSINE
            ),
            metadata=expected,
        )
        return
    found = client.get_collection(name).config.metadata
    if found != expected:
        raise IndexingError(f"collection {name!r} has {found}, we need {expected}")


def delete_old_points(
    client: QdrantClient, name: str, keep: list[models.PointStruct]
) -> None:
    """Delete every point that is not in `keep`."""
    kept = models.HasIdCondition(has_id=[point.id for point in keep])
    client.delete(name, points_selector=models.Filter(must_not=kept))


def save_chunks(
    client: QdrantClient,
    name: str,
    chunks: list[Chunk],
    vectors: list[Vector],
    embedding: EmbeddingSettings,
) -> None:
    """Make the collection contain exactly these chunks."""
    if not chunks:
        raise IndexingError("no chunks found, so nothing was changed")
    points = make_points(chunks, vectors)
    prepare_collection(client, name, embedding)
    client.upload_points(name, points, wait=True)
    delete_old_points(client, name, keep=points)


def main() -> None:
    """Embed every chunk, save everything and print the number of points."""
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    chunks = collect_chunks(settings.ingest)
    texts = [chunk.text for chunk in chunks]
    with httpx.Client(
        base_url=settings.ollama_base_url, timeout=settings.embedding.timeout_s
    ) as client:
        vectors = embed_documents(client, texts, settings.embedding)

    qdrant = QdrantClient(url=settings.qdrant_url)
    name = settings.qdrant_collection
    save_chunks(qdrant, name, chunks, vectors, settings.embedding)
    print(f"{len(chunks)} chunks, {qdrant.count(name).count} points in {name!r}")


if __name__ == "__main__":
    main()
