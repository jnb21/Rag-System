import pytest

from level1_load.loader import Page
from level2_chunk.chunker import Chunk, chunk_pages, split_text


def test_chunks_overlap():
    assert split_text("a b c d e f g", size=4, overlap=1) == ["a b c d", "d e f g"]


def test_last_chunk_is_not_just_repeated_overlap():
    assert split_text("a b c d", size=4, overlap=2) == ["a b c d"]


def test_no_words_are_lost():
    words = [str(n) for n in range(1000)]
    pieces = split_text(" ".join(words))
    assert {word for piece in pieces for word in piece.split()} == set(words)


def test_empty_text_gives_no_chunks():
    assert split_text("  \n ") == []


@pytest.mark.parametrize("size, overlap", [(0, 0), (5, 5), (5, -1)])
def test_invalid_settings_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        split_text("a b c", size, overlap)


def test_chunks_keep_their_source_and_page():
    pages = [Page("a.pdf", 1, "one two"), Page("a.pdf", 2, "three")]
    assert chunk_pages(pages) == [Chunk("a.pdf", 1, "one two"), Chunk("a.pdf", 2, "three")]
