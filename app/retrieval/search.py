"""Find the chunks that fit a question best."""

from dataclasses import dataclass

import httpx
from qdrant_client import QdrantClient

from app.config import Settings
from app.ingest.chunk import Chunk
from app.llm.embed import Vector, embed_query


@dataclass(frozen=True, slots=True)
class Hit:
    """A chunk we found, and how well it fits the question."""

    chunk: Chunk
    score: float


def find_nearest(
    client: QdrantClient, name: str, vector: Vector, limit: int
) -> list[Hit]:
    """The `limit` chunks cleasest to the vector, best first."""
    result = client.query_points(name, query=vector, limit=limit)
    return [
        Hit(chunk=Chunk(**(point.payload or {})), score=point.score)
        for point in result.points
    ]


def search(
    ollama: httpx.Client, qdrant: QdrantClient, question: str, settings: Settings
) -> list[Hit]:
    """The best chunks for a question, best first."""
    vector = embed_query(ollama, question, settings.embedding)
    return find_nearest(
        qdrant, settings.qdrant_collection, vector, settings.retrieval.top_k
    )
