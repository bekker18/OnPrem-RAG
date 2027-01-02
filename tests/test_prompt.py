"""Unit tests for app/llm/prompt.py and the files in prompts/."""

from app.ingest.chunk import Chunk
from app.llm.prompt import build_messages, citation_label, format_context

CHUNK = Chunk(
    source="a.pdf",
    topic="hypertension",
    page=23,
    page_label="v",
    section=None,
    index=0,
    text="Some text.",
)


def test_label_uses_the_printed_page_number():
    assert citation_label(CHUNK) == "[a.pdf, p. v]"


def test_every_chunk_has_its_label_above_it():
    context = format_context([CHUNK, CHUNK])

    assert context == "[a.pdf, p. v]\nSome text.\n\n[a.pdf, p. v]\nSome text."


def test_messages_have_the_rules_the_context_and_the_question():
    system, user = build_messages("What is this?", [CHUNK])

    assert system["role"] == "system"
    assert "Use only the passages" in system["content"]
    assert user["role"] == "user"
    assert "[a.pdf, p. v]\nSome text." in user["content"]
    assert "Question: What is this?" in user["content"]


def test_curly_brackets_in_the_question_are_safe():
    _, user = build_messages("What does {context} mean?", [CHUNK])

    assert "Question: What does {context} mean?" in user["content"]
