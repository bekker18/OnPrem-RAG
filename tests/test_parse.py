"""Unit tests for app/ingest/parse.py, on small PDFs built inside each test."""

import logging
from pathlib import Path

import pymupdf
import pytest

from app.config import IngestSettings
from app.ingest.parse import clean_text, iter_documents, parse_pdf

BODY = "Some body text on this page."
TOC_EXCLUDE = [r"^_", r"^(Fig|Figure|Box|Table)\b"]


def make_pdf(
    path: Path,
    texts: list[str],
    toc: list[list[int | str]] | None = None,
    roman_labels: bool = False,
) -> Path:
    """Write a PDF with one page per text, optionally with a TOC and page labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as doc:
        for text in texts:
            doc.new_page().insert_text((72, 72), text)
        if toc:
            doc.set_toc(toc)
        if roman_labels:
            doc.set_page_labels([{"startpage": 0, "style": "r", "firstpagenum": 1}])
        doc.save(path)
    return path


def settings(**ingest: object) -> IngestSettings:
    """IngestSettings built the same way as from settings.yaml (plain dicts)."""
    return IngestSettings.model_validate({"min_page_chars": 0, **ingest})


def test_page_range_and_near_empty_pages(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [BODY, BODY, "x", BODY, BODY])
    config = settings(min_page_chars=10, documents={"a.pdf": {"pages": [2, 4]}})

    records = parse_pdf(pdf, "topic", config)

    # Pages 1 and 5 are outside the range; page 3 is too short.
    assert [r.page for r in records] == [2, 4]
    assert records[0].text == BODY
    assert (records[0].source, records[0].topic) == ("a.pdf", "topic")


@pytest.mark.parametrize(
    ("roman_labels", "override", "expected"),
    [
        (False, {}, "2"),  # no label, no offset: the PDF page number
        (False, {"page_label_offset": 190}, "192"),  # no label: PDF page + offset
        (True, {"page_label_offset": 190}, "ii"),  # the PDF's own label wins
    ],
    ids=["pdf-page", "offset", "pdf-label"],
)
def test_page_label(tmp_path, roman_labels, override, expected):
    pdf = make_pdf(tmp_path / "a.pdf", [BODY, BODY], roman_labels=roman_labels)

    records = parse_pdf(pdf, "topic", settings(documents={"a.pdf": override}))

    assert records[1].page_label == expected


def test_sections_from_filtered_toc(tmp_path):
    toc = [
        [1, "_Ref143520825", 4],  # Word bookmark
        [1, "Fig. 1\tA figure", 3],  # figure caption, out of page order
        [1, "Chapter 1", 2],
        [2, "1.1\tFirst section", 3],  # tab inside the title
        [1, "Chapter 2", 5],
    ]
    pdf = make_pdf(tmp_path / "a.pdf", [BODY] * 5, toc=toc)

    records = parse_pdf(pdf, "topic", settings(toc_exclude=TOC_EXCLUDE))

    assert [r.section for r in records] == [
        None,  # before the first heading
        "Chapter 1",
        "1.1 First section",
        "1.1 First section",  # the bookmark on page 4 is ignored
        "Chapter 2",
    ]


def test_clean_text_joins_soft_hyphens_and_collapses_whitespace():
    assert clean_text("high\u00ad\nest  among\tadults\n") == "highest among adults"


def test_page_range_beyond_end_of_file(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [BODY, BODY])

    with pytest.raises(ValueError, match="a.pdf"):
        parse_pdf(pdf, "topic", settings(documents={"a.pdf": {"pages": [1, 3]}}))


def test_iter_documents_topics_and_missing_config_entry(tmp_path, caplog):
    make_pdf(tmp_path / "hypertension" / "a.pdf", [BODY])
    make_pdf(tmp_path / "tobacco" / "b.pdf", [BODY])
    config = settings(raw_dir=tmp_path, documents={"c.pdf": {"pages": [1, 1]}})

    with caplog.at_level(logging.WARNING):
        found = list(iter_documents(config))

    assert [(path.name, topic) for path, topic in found] == [
        ("a.pdf", "hypertension"),
        ("b.pdf", "tobacco"),
    ]
    assert "c.pdf" in caplog.text  # configured, but no such file


def test_iter_documents_rejects_duplicate_filenames(tmp_path):
    make_pdf(tmp_path / "hypertension" / "a.pdf", [BODY])
    make_pdf(tmp_path / "tobacco" / "a.pdf", [BODY])

    with pytest.raises(ValueError, match="unique"):
        list(iter_documents(settings(raw_dir=tmp_path)))
