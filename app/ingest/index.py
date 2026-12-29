"""Read, cut and embed all documents. Step 2e will also save them in Qdrant.

Run `python -m app.ingest.index`.
"""

import logging

import httpx

from app.config import IngestSettings, get_settings
from app.ingest.chunk import Chunk, chunk_page, load_token_counter
from app.ingest.parse import iter_documents, parse_pdf
from app.llm.embed import embed_documents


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


def main() -> None:
    """Embed every chunk and print how many vectors we got."""
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    chunks = collect_chunks(settings.ingest)
    texts = [chunk.text for chunk in chunks]
    with httpx.Client(
        base_url=settings.ollama_base_url, timeout=settings.embedding.timeout_s
    ) as client:
        vectors = embed_documents(client, texts, settings.embedding)
    print(f"{len(chunks)} chunks, {len(vectors)} vectors")


if __name__ == "__main__":
    main()
