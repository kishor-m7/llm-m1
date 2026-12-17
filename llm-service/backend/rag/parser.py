
from pathlib import Path

import pdfplumber
from pypdf import PdfReader


def _clean_text(text: str | None) -> str:
    if not text:
        return ""

    return "\n".join(
        line.strip()
        for line in text.splitlines()
        if line.strip()
    )


def _format_tables(tables: list) -> str:
    formatted = []

    for number, table in enumerate(tables, start=1):
        if not table:
            continue

        rows = []

        for row in table:
            if not row:
                continue

            cells = [
                str(cell).strip().replace("\n", " ")
                if cell is not None else ""
                for cell in row
            ]

            if any(cells):
                rows.append(" | ".join(cells))

        if rows:
            formatted.append(
                f"TABLE {number}:\n" + "\n".join(rows)
            )

    return "\n\n".join(formatted)


def parse_pdf(file_path: str | Path) -> list[dict]:
    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    reader = PdfReader(str(pdf_path))

    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported.")

    extracted_pages = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):

            table_objects = page.find_tables()
            tables = [
                table.extract()
                for table in table_objects
            ]

            table_boxes = [
                table.bbox for table in table_objects
            ]

            def outside_tables(obj):
                if obj.get("object_type") != "char":
                    return True

                x = (obj["x0"] + obj["x1"]) / 2
                y = (obj["top"] + obj["bottom"]) / 2

                return not any(
                    x0 <= x <= x1 and top <= y <= bottom
                    for x0, top, x1, bottom in table_boxes
                )

            text_page = page.filter(outside_tables)
            page_text = _clean_text(text_page.extract_text())

            table_text = _format_tables(tables)

            combined_text = "\n\n".join(
                part
                for part in [page_text, table_text]
                if part
            )

            if combined_text.strip():
                extracted_pages.append({
                    "source": pdf_path.name,
                    "page_number": page_number,
                    "text": combined_text,
                })

    if not extracted_pages:
        raise ValueError(
            "No extractable text found. OCR may be required."
        )

    return extracted_pages
