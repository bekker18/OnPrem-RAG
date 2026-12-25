"""Parse PDFs into one record per page with the metadata needed for citations.

Run `python -m app.ingest.parse` for per-file summary.
"""

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from app.config import DocumentOverride, IngestSettings, get_settings

logger = logging.getLogger(__name__)

# Expand ligatures such as "ﬁ" into "fi", so that keyword search can match them later.
TEXT_FLAGS = pymupdf.TEXTFLAGS_BLOCKS & ~pymupdf.TEXT_PRESERVE_LIGATURES

# A soft hyphen marks where a word was split across lines: drop it and the line break.
SOFT_HYPHEN = re.compile(r"\u00ad\s*")


@dataclass(frozen=True, slots=True)
class PageRecord:
    """One page of one document, ready for chunking."""

    source: str  # filename, used in citations
    topic: str  # name of the sub-folder of raw_dir, e.g. "hypertenstion"
    page: int  # 1-based PDF page number: unambiguous, used for ranges and IDs
    page_label: str  # printed page number, used in citations
    section: str | None  # heading the page belogns to, from the table of content
    text: str


def clean_text(text: str) -> str:
    """Join words split by a soft hyphen and collapse all whitespace to single spaces."""
    return " ".join(SOFT_HYPHEN.sub("", text).split())


def page_text(page: pymupdf.Page) -> str:
    """The page's text: one paragraph per text block, separated by black lines."""
    blocks = page.get_text("blocks", flags=TEXT_FLAGS)
    # A block is (x0, y0, x1, y1, text, block_no, block_type); type 0 is text.
    paragraphs = (clean_text(block[4]) for block in blocks if block[6] == 0)
    return "\n\n".join(p for p in paragraphs if p)


def page_label(page: pymupdf.Page, number: int, offset: int) -> str:
    """The printed page number: the PDF's own label, else PDF page number + offset."""
    return page.get_label() or str(number + offset)


def section_starts(
    doc: pymupdf.Document, exclude: list[re.Pattern[str]]
) -> list[tuple[int, str]]:
    """(first page, title) of each real heading in the table of contents, by page.

    Levels are ignored: some PDFs (Word exports) number them wrongly,
    and the heading that started most recenly is the deepest one anyway."""
    starts = []
    for _level, title, page in doc.get_toc():
        title = " ".join(title.split())  # titles can contain tabs
        if page >= 1 and title and not any(p.search(title) for p in exclude):
            starts.append((page, title))
    # sort() is stable: headings on the same page keep their order from the TOC.
    starts.sort(key=lambda start: start[0])
    return starts


def section_for(page: int, starts: list[tuple[int, str]]) -> str | None:
    """Title of the last heading that starts on or before `page`."""
    current = None
    for start, title in starts:
        if start > page:
            break
        current = title
    return current


def parse_pdf(path: Path, topic: str, settings: IngestSettings) -> list[PageRecord]:
    """One PageRecord per kept pageL within the configured range, not near-empty."""
    override = settings.documents.get(path.name, DocumentOverride())
    records = []
    with pymupdf.open(path) as doc:
        first, last = override.pages or (1, doc.page_count)
        if last > doc.page_count:
            raise ValueError(f"{path.name} has only {doc.page_count} pages")
        starts = section_starts(doc, settings.toc_exclude)
        for number in range(first, last + 1):
            page = doc[number - 1]  # PyMuPDF counts pages from 0
            text = page_text(page)
            if len(text) < settings.min_page_chars:
                continue
            records.append(
                PageRecord(
                    source=path.name,
                    topic=topic,
                    page=number,
                    page_label=page_label(page, number, override.page_label_offset),
                    section=section_for(number, starts),
                    text=text,
                )
            )
    return records


def iter_documents(settings: IngestSettings) -> Iterator[tuple[Path, str]]:
    """Yield (path, topic) for every PDF in raw_dir/<topic>/, in a stable order."""
    paths = sorted(settings.raw_dir.glob("*/*.pdf"))
    names = [path.name for path in paths]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Filenames must be unique across topics: {duplicates}")
    missing = sorted(settings.documents.keys() - set(names))
    if missing:
        logger.warning("In settings.yaml but not in %s: %s", settings.raw_dir, missing)
    for path in paths:
        yield path, path.parent.name


def main() -> None:
    """Print how many pages are kept per file, with the first and last page."""
    logging.basicConfig(level=logging.INFO)
    settings = get_settings().ingest
    for path, topic in iter_documents(settings):
        records = parse_pdf(path, topic, settings)
        if not records:
            print(f"{topic}/{path.name}: 0 pages kept")
            continue
        first, last = records[0], records[-1]
        print(
            f"{topic}/{path.name}: {len(records)} pages kept, "
            f"PDF {first.page}-{last.page}, labels {first.page_label}-{last.page_label}"
        )


if __name__ == "__main__":
    main()
