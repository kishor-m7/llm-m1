"""CLI script to compare PyMuPDF, pdfplumber, RapidOCR, and Gemini Vision across text, table, and scan pages."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from app.config import get_settings
from ingest.parser import format_table_as_markdown, parse_scan_with_gemini_vision, parse_scan_with_rapidocr


def _measure_page(pdf_path: Path, page_num: int, *, include_gemini_vision: bool = False) -> dict[str, str | int | float]:
    import fitz
    import pdfplumber

    cfg = get_settings()
    idx = page_num - 1
    with fitz.open(pdf_path) as fitz_doc, pdfplumber.open(pdf_path) as plumber_doc:
        if idx < 0 or idx >= len(fitz_doc):
            raise ValueError(f"Page {page_num} out of range (1..{len(fitz_doc)})")

        t0 = time.perf_counter()
        fitz_text = (fitz_doc[idx].get_text("text") or "").strip()
        fitz_ms = round((time.perf_counter() - t0) * 1000, 1)

        t1 = time.perf_counter()
        p_page = plumber_doc.pages[idx]
        tables = p_page.extract_tables() or []
        plumber_text = (p_page.extract_text() or "").strip()
        plumber_ms = round((time.perf_counter() - t1) * 1000, 1)

        pix = fitz_doc[idx].get_pixmap(dpi=150)
        png_bytes = pix.tobytes("png")

        t2 = time.perf_counter()
        try:
            rapid_text = parse_scan_with_rapidocr(png_bytes)
            rapid_words = len(rapid_text.split())
        except Exception as exc:
            rapid_words = 0
        rapid_ms = round((time.perf_counter() - t2) * 1000, 1)

        gemini_col = "skipped"
        if include_gemini_vision:
            t3 = time.perf_counter()
            try:
                g_text = parse_scan_with_gemini_vision(png_bytes, cfg)
                g_ms = round((time.perf_counter() - t3) * 1000, 1)
                gemini_col = f"{len(g_text.split())} ({g_ms} ms)"
            except Exception as exc:
                gemini_col = f"error ({type(exc).__name__})"

    return {
        "page": page_num,
        "fitz_words": len(fitz_text.split()),
        "fitz_ms": fitz_ms,
        "plumber_tables": len(tables),
        "plumber_words": len(plumber_text.split()),
        "plumber_ms": plumber_ms,
        "rapid_words": rapid_words,
        "rapid_ms": rapid_ms,
        "gemini_col": gemini_col,
        "table_preview": "yes" if tables and format_table_as_markdown(tables[0]) else "no",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare PDF parsers across text, table, and scan pages.")
    parser.add_argument("--pdf", type=Path, default=None, help="Path to PDF file (defaults to first PDF in data/raw).")
    parser.add_argument("--text-page", type=int, default=2, help="1-based text page number.")
    parser.add_argument("--table-page", type=int, default=3, help="1-based table page number.")
    parser.add_argument("--scan-page", type=int, default=1, help="1-based scanned page number.")
    args = parser.parse_args()

    pdf_path = args.pdf
    if pdf_path is None:
        raw_dir = Path("data/raw")
        pdfs = sorted(raw_dir.glob("*.pdf"))
        if not pdfs:
            raise SystemExit("No PDF found in data/raw. Pass --pdf <path> or add a PDF to data/raw.")
        pdf_path = pdfs[0]

    rows = [
        ("Text", _measure_page(pdf_path, args.text_page, include_gemini_vision=False)),
        ("Table", _measure_page(pdf_path, args.table_page, include_gemini_vision=False)),
        ("Scan", _measure_page(pdf_path, args.scan_page, include_gemini_vision=True)),
    ]

    print(f"# Parser Comparison: `{pdf_path.name}`\n")
    print("| Page Type | Page # | PyMuPDF Words (ms) | pdfplumber Tables / Words (ms) | RapidOCR Words (ms) | Gemini Vision Words (ms) |")
    print("| --- | --- | --- | --- | --- | --- |")
    for label, stats in rows:
        print(
            f"| {label} | {stats['page']} | {stats['fitz_words']} ({stats['fitz_ms']} ms) | "
            f"{stats['plumber_tables']} tables / {stats['plumber_words']} ({stats['plumber_ms']} ms) | "
            f"{stats['rapid_words']} ({stats['rapid_ms']} ms) | {stats['gemini_col']} |"
        )


if __name__ == "__main__":
    main()
