"""Level 1: turn PDFs into text, keeping track of file and page."""

import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Page:
    source: str
    number: int  # 1-based, as a PDF viewer shows it
    text: str


def load_pdf(path):
    """Return the pages of one PDF that contain text.

    Scanned pages hold only images, so they produce no text and are left out.
    """
    path = Path(path)
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(Page(source=path.name, number=number, text=text))
    return pages


def load_folder(folder):
    """Load every PDF in a folder, skipping (with a warning) any that can't be used."""
    folder = Path(folder)
    paths = sorted(p for p in folder.glob("*") if p.suffix.lower() == ".pdf")
    if not paths:
        raise ValueError(f"No PDF files found in {folder}/")

    pages = []
    for path in paths:
        try:
            found = load_pdf(path)
        except Exception as error:  # damaged PDFs fail in many ways inside pypdf
            logger.warning("Skipping %s: could not read it (%s)", path.name, error)
            continue
        if not found:
            logger.warning("Skipping %s: no text found (is it a scan?)", path.name)
        pages.extend(found)

    if not pages:
        raise ValueError(f"None of the PDFs in {folder}/ contain readable text")
    return pages
