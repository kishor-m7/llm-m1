"""PDF page parser routing text, table, and scanned pages with section title quality checks."""

from __future__ import annotations

from dataclasses import dataclass
import io
import logging
from pathlib import Path
import re
import time
from typing import Optional

import numpy as np

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_RAPID_OCR_ENGINE = None
_BULLET_AND_PUNCT_RE = re.compile(r"^[\s\uf0b7\u2022\u25e6\u25aa\u25ab\u00b7•·\-\*–—_.,:;!?|/\\()\[\]{}]+$")


@dataclass
class ParsedPage:
    """Extracted content and provenance metadata for a single PDF page."""

    source: str
    page: int
    page_type: str  # "text" | "table" | "scan"
    section: str
    text: str
    needs_review: bool = False
    review_reason: str = ""


def check_section_title(title: str) -> tuple[bool, str]:
    """Flag section titles that are digits-only or contain fewer than 3 letters."""
    cleaned = (title or "").strip()
    if not cleaned:
        return True, "needs a person to check"
    if cleaned.isdigit():
        return True, "needs a person to check"
    letter_count = sum(1 for ch in cleaned if ch.isalpha())
    if letter_count < 3:
        return True, "needs a person to check"
    return False, ""


# Alias matching prompt terminology
check_title_quality = check_section_title


def _infer_section_title(text: str, page_num: int) -> str:
    for line in text.splitlines():
        candidate = line.strip().lstrip("#").strip()
        if not candidate or _BULLET_AND_PUNCT_RE.match(candidate):
            continue
        if len(candidate) <= 120:
            return candidate
    return f"Page {page_num}"


def format_table_as_markdown(rows: list[list[Optional[str]]]) -> str:
    """Convert a 2D list of cells from pdfplumber into a Markdown table."""
    if not rows:
        return ""
    cleaned_rows = [
        [(" ".join((cell or "").split())).replace("|", "\\|") for cell in row]
        for row in rows
        if any(cell and cell.strip() for cell in row)
    ]
    if not cleaned_rows:
        return ""
    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, separator, *body])


def _get_rapidocr_engine():
    global _RAPID_OCR_ENGINE
    if _RAPID_OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
        except ImportError:
            from rapidocr import RapidOCR  # type: ignore
        _RAPID_OCR_ENGINE = RapidOCR()
    return _RAPID_OCR_ENGINE


def parse_scan_with_rapidocr(png_bytes: bytes) -> str:
    """Run local offline OCR on PNG bytes using RapidOCR and join lines in reading order."""
    from PIL import Image

    engine = _get_rapidocr_engine()
    image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    img_array = np.asarray(image)

    result = engine(img_array)
    # rapidocr >= 3.x returns an output object with .txts
    if hasattr(result, "txts") and result.txts is not None:
        lines = [str(t).strip() for t in result.txts if str(t).strip()]
        return "\n".join(lines).strip()

    # rapidocr_onnxruntime returns (entries, elapse) where entries = [[box, text, score], ...]
    entries = result[0] if isinstance(result, tuple) else result
    if not entries:
        return ""
    lines = [str(entry[1]).strip() for entry in entries if len(entry) >= 2 and str(entry[1]).strip()]
    return "\n".join(lines).strip()


def parse_scan_with_gemini_vision(png_bytes: bytes, settings: Settings) -> str:
    """Transcribe a scanned page with Gemini Vision using 3 retries (2s backoff) and 2.5-flash fallback."""
    if not Settings.is_key_configured(settings.GEMINI_API_KEY):
        raise RuntimeError("GEMINI_API_KEY is not configured for Gemini Vision OCR.")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.GEMINI_API_KEY)
    models_to_try = [settings.GEMINI_MODEL]
    if settings.GEMINI_MODEL != "gemini-2.5-flash":
        models_to_try.append("gemini-2.5-flash")

    last_exc: Optional[Exception] = None
    for model_name in models_to_try:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                        "Transcribe all text and tables from this scanned page accurately in plain text or Markdown. Return only the transcribed content.",
                    ],
                )
                return (response.text or "").strip()
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if ("503" in msg or "429" in msg) and attempt < 2:
                    time.sleep(2)
                    continue
                break
    raise RuntimeError(f"Gemini Vision OCR failed: {last_exc}")


def _ocr_with_tesseract(image_bytes: bytes) -> str:
    from PIL import Image
    import pytesseract

    image = Image.open(io.BytesIO(image_bytes))
    return pytesseract.image_to_string(image).strip()


def parse_pdf(
    pdf_path: str | Path,
    settings: Optional[Settings] = None,
    *,
    min_words_for_text: int = 20,
) -> list[ParsedPage]:
    """Parse a PDF file, routing each page to PyMuPDF, pdfplumber, or RapidOCR/Vision OCR."""
    import fitz  # PyMuPDF
    import pdfplumber

    cfg = settings or get_settings()
    path = Path(pdf_path)
    source_name = path.name
    parsed_pages: list[ParsedPage] = []

    with fitz.open(path) as fitz_doc, pdfplumber.open(path) as plumber_doc:
        for idx in range(len(fitz_doc)):
            page_num = idx + 1
            fitz_page = fitz_doc[idx]
            raw_text = (fitz_page.get_text("text") or "").strip()
            word_count = len(raw_text.split())

            # 1. Scanned / image-heavy page (< min_words_for_text words)
            if word_count < min_words_for_text:
                pix = fitz_page.get_pixmap(dpi=200)
                img_bytes = pix.tobytes("png")
                ocr_text = ""
                try:
                    ocr_text = parse_scan_with_rapidocr(img_bytes)
                except Exception as exc:
                    logger.warning("RapidOCR failed on %s p.%d (%s); trying Gemini Vision.", source_name, page_num, exc)

                if not ocr_text:
                    try:
                        ocr_text = parse_scan_with_gemini_vision(img_bytes, cfg)
                    except Exception as g_exc:
                        logger.warning("Gemini Vision OCR failed on %s p.%d (%s).", source_name, page_num, g_exc)
                        ocr_text = raw_text

                section = _infer_section_title(ocr_text, page_num)
                needs_review, reason = check_section_title(section)
                parsed_pages.append(
                    ParsedPage(
                        source=source_name,
                        page=page_num,
                        page_type="scan",
                        section=section,
                        text=ocr_text,
                        needs_review=needs_review,
                        review_reason=reason,
                    )
                )
                continue

            # 2. Check for tables via pdfplumber
            plumber_page = plumber_doc.pages[idx]
            tables = plumber_page.extract_tables() or []
            if tables:
                md_tables = [format_table_as_markdown(tbl) for tbl in tables]
                md_tables = [t for t in md_tables if t]
                if md_tables:
                    combined = raw_text + "\n\n" + "\n\n".join(md_tables) if raw_text else "\n\n".join(md_tables)
                    section = _infer_section_title(raw_text or md_tables[0], page_num)
                    needs_review, reason = check_section_title(section)
                    parsed_pages.append(
                        ParsedPage(
                            source=source_name,
                            page=page_num,
                            page_type="table",
                            section=section,
                            text=combined.strip(),
                            needs_review=needs_review,
                            review_reason=reason,
                        )
                    )
                    continue

            # 3. Normal text page via PyMuPDF
            section = _infer_section_title(raw_text, page_num)
            needs_review, reason = check_section_title(section)
            parsed_pages.append(
                ParsedPage(
                    source=source_name,
                    page=page_num,
                    page_type="text",
                    section=section,
                    text=raw_text,
                    needs_review=needs_review,
                    review_reason=reason,
                )
            )

    return parsed_pages
