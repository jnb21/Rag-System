"""Level 2: split pages into small overlapping chunks."""

from dataclasses import dataclass

# The embedding model reads at most 256 tokens and ignores the rest. English
# averages roughly 1.3 tokens per word, so 150 words leaves a safety margin.
CHUNK_WORDS = 150
OVERLAP_WORDS = 30


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int
    text: str


def split_text(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Split text into runs of `size` words, each repeating the last `overlap` words.

    The overlap keeps a sentence that crosses a boundary whole in one chunk.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("size must be positive and overlap must be between 0 and size - 1")

    words = text.split()
    pieces = []
    start = 0
    while start < len(words):
        pieces.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return pieces


def chunk_pages(pages, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Chunk each page separately, so every chunk can cite one exact page."""
    return [
        Chunk(source=page.source, page=page.number, text=piece)
        for page in pages
        for piece in split_text(page.text, size, overlap)
    ]
