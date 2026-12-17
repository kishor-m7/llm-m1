
from pathlib import Path

import pytest

from rag.parser import parse_pdf


PDF_PATH = (
    Path(__file__).parent.parent
    / "data"
    / "documents"
    / "Module_VI_Deep learning Models.pdf"
)


def test_pdf_exists():
    assert PDF_PATH.exists()


def test_pdf_extraction():
    pages = parse_pdf(PDF_PATH)

    assert len(pages) > 0


def test_page_metadata():
    pages = parse_pdf(PDF_PATH)

    for page in pages:
        assert "source" in page
        assert "page_number" in page
        assert "text" in page
        assert isinstance(page["page_number"], int)
        assert page["text"].strip()


def test_course_code_extraction():
    pages = parse_pdf(PDF_PATH)

    matching_pages = [
        page for page in pages
        if "BERT" in page["text"].upper()
    ]

    assert matching_pages

    extracted_text = " ".join(
        page["text"] for page in matching_pages
    )

    assert "BERT" in extracted_text.upper()
    assert "TRANSFORMER" in extracted_text.upper()


def test_invalid_file():
    with pytest.raises(FileNotFoundError):
        parse_pdf("missing_document.pdf")


def test_invalid_extension(tmp_path):
    invalid_file = tmp_path / "sample.txt"
    invalid_file.write_text("sample text")

    with pytest.raises(ValueError):
        parse_pdf(invalid_file)
