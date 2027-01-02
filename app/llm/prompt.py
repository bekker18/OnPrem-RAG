"""Build themessages for the LLM from the files in prompts/."""

from pathlib import Path

from app.ingest.chunk import Chunk

# Anchored to this file, so it is found from any working directory.
PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "prompts"

Message = dict[str, str]


def load_prompt(filename: str) -> str:
    """The text of one file in prompts/."""
    return (PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()


def citation_label(chunk: Chunk) -> str:
    """The label above a chunk. The model copies it to cite the chunk."""
    return f"[{chunk.source}, p. {chunk.page_label}]"


def format_context(chunks: list[Chunk]) -> str:
    """All chunks as one text, each with tis label above it."""
    return "\n\n".join(f"{citation_label(chunk)}\n{chunk.text}" for chunk in chunks)


def build_messages(question: str, chunks: list[Chunk]) -> list[Message]:
    """The rules and the filled template, ready to send to the LLM."""
    template = load_prompt("answer.md")
    user = template.format(context=format_context(chunks), question=question)
    return [
        {"role": "system", "content": load_prompt("system.md")},
        {"role": "user", "content": user},
    ]
