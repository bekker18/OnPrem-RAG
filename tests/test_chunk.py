"""Unit tests for app/ingest/chunk.py. In most tests, one word is one token."""

import pytest

from app.config import Settings
from app.ingest.chunk import chunk_page, load_token_counter, split_text
from app.ingest.parse import PageRecord


def count_words(text: str) -> int:
    return len(text.split())


def test_short_text_is_one_chunk():
    text = "One two. Three four."

    assert split_text(text, count_words, max_tokens=10, overlap_tokens=2) == [text]


def test_cuts_between_sentences_and_repeats_the_last_one():
    text = "A one. B two. C three. D four."

    assert split_text(text, count_words, max_tokens=6, overlap_tokens=2) == [
        "A one. B two. C three.",
        "C three. D four.",
    ]


def test_long_sentence_is_cut_between_words():
    text = "a b c d e f g h"

    assert split_text(text, count_words, max_tokens=4, overlap_tokens=1) == [
        "a b c d",
        "d e f g",
        "g h",
    ]


def test_empty_text_gives_no_chunks():
    assert split_text("", count_words, max_tokens=10, overlap_tokens=2) == []


def test_blank_lines_are_kept():
    text = "Drug A 10 mg\n\nDrug B 20 mg"

    assert split_text(text, count_words, max_tokens=10, overlap_tokens=0) == [text]


@pytest.mark.parametrize("overlap", [0, 3, 9])
def test_no_chunk_is_too_big_and_no_word_is_lost(overlap):
    words = [f"w{i}." if i % 7 == 0 else f"w{i}" for i in range(200)]

    chunks = split_text(" ".join(words), count_words, 10, overlap)

    assert all(count_words(chunk) <= 10 for chunk in chunks)
    assert {word for chunk in chunks for word in chunk.split()} == set(words)


def test_chunk_page_keeps_metadata_and_numbers_the_chunks():
    record = PageRecord("a.pdf", "hypertension", 453, "435", "12.4", "A one. B two.")

    chunks = chunk_page(record, count_words, max_tokens=2, overlap_tokens=0)

    assert [(c.index, c.text) for c in chunks] == [(0, "A one."), (1, "B two.")]
    assert (chunks[1].source, chunks[1].page_label) == ("a.pdf", "435")


def test_real_tokenizer_cuts_rare_words_into_parts():
    count = load_token_counter(Settings().ingest.tokenizer_file)

    assert count("blood pressure") == 2
    assert count("antihypertensive") > 1
