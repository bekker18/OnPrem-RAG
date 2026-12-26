"""Split parsed pages into small, overlapping chunks.

Run `python -m app.ingest.chunk` for a per-file summary.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

from app.config import get_settings
from app.ingest.parse import PageRecord, iter_documents, parse_pdf

# Any function that takes a text and returns its number of tokens.
TokenCounter = Callable[[str], int]

# Cut right after a blank line, or right after the space that follows . ! or ?
CUT = re.compile(r"(?<=\n\n)|(?<=[.!?] )")


@dataclass(frozen=True, slots=True)
class Chunk:
    """A small part of one page, with everything needed to cite it."""

    source: str
    topic: str
    page: int
    page_label: str
    section: str | None
    index: int  # position within the page: 0, 1, 2, ...
    text: str


def load_token_counter(path: Path) -> TokenCounter:
    """A function that counts tokens the same way the embedding model does."""
    tokenizer = Tokenizer.from_file(path).compile()
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))


def split_pieces(text: str, count: TokenCounter, max_tokens: int) -> list[str]:
    """Cut text into sentences. Cut a sentence into words only if it is too long."""
    pieces = []
    for sentence in CUT.split(text):
        if count(sentence) <= max_tokens:
            pieces.append(sentence)
        else:
            pieces.extend(re.findall(r"\S+\s*", sentence))
    return pieces


def take_overlap(pieces: list[str], count: TokenCounter, limit: int) -> list[str]:
    """The last pieces that fit together in `limit` tokens."""
    overlap: list[str] = []
    for piece in reversed(pieces):
        if count("".join([piece, *overlap])) > limit:
            break
        overlap.insert(0, piece)
    return overlap


def split_text(
    text: str, count: TokenCounter, max_tokens: int, overlap_tokens: int
) -> list[str]:
    """Fill chunks with pieces. Each new chunk starts with the end of the last one."""
    chunks = []
    current: list[str] = []
    for piece in split_pieces(text, count, max_tokens):
        if current and count("".join([*current, piece])) > max_tokens:
            chunks.append("".join(current))
            room = max_tokens - count(piece)
            current = take_overlap(current, count, min(overlap_tokens, room))
        current.append(piece)
    chunks.append("".join(current))
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def chunk_page(
    record: PageRecord, count: TokenCounter, max_tokens: int, overlap_tokens: int
) -> list[Chunk]:
    """Split one page. Every chunk keeps the page's metadata."""
    texts = split_text(record.text, count, max_tokens, overlap_tokens)
    return [
        Chunk(
            source=record.source,
            topic=record.topic,
            page=record.page,
            page_label=record.page_label,
            section=record.section,
            index=index,
            text=text,
        )
        for index, text in enumerate(texts)
    ]


def main() -> None:
    """Print the number of chunks and their sizes per file."""
    settings = get_settings().ingest
    count = load_token_counter(settings.tokenizer_file)
    for path, topic in iter_documents(settings):
        sizes = []
        for record in parse_pdf(path, topic, settings):
            chunks = chunk_page(
                record, count, settings.chunk_tokens, settings.chunk_overlap_tokens
            )
            sizes.extend(count(chunk.text) for chunk in chunks)
        print(f"{path.name}: {len(sizes)} chunks, largest {max(sizes, default=0)}")


if __name__ == "__main__":
    main()
