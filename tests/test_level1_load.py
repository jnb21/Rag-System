import pytest

from level1_load.loader import Page, load_folder, load_pdf


def test_keeps_page_numbers_and_drops_blank_pages(make_pdf):
    path = make_pdf("a.pdf", ["First page", "", "Third page"])
    assert load_pdf(path) == [Page("a.pdf", 1, "First page"), Page("a.pdf", 3, "Third page")]


def test_loads_all_pdfs_including_uppercase_extension(make_pdf, tmp_path):
    make_pdf("a.pdf", ["Alpha"])
    make_pdf("B.PDF", ["Beta"])
    (tmp_path / "notes.txt").write_text("not a PDF")
    assert {page.source for page in load_folder(tmp_path)} == {"a.pdf", "B.PDF"}


def test_unusable_pdfs_are_skipped_with_a_warning(make_pdf, tmp_path, caplog):
    make_pdf("good.pdf", ["Useful"])
    make_pdf("scan.pdf", [""])
    (tmp_path / "broken.pdf").write_bytes(b"this is not a pdf")
    assert [page.source for page in load_folder(tmp_path)] == ["good.pdf"]
    assert "broken.pdf" in caplog.text and "scan.pdf" in caplog.text


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="No PDF files"):
        load_folder(tmp_path)


def test_only_scans_is_an_error(make_pdf, tmp_path):
    make_pdf("scan.pdf", [""])
    with pytest.raises(ValueError, match="readable text"):
        load_folder(tmp_path)
