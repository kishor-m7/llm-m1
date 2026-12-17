from typing import Any


DEFAULT_CHUNK_SIZE = 120
DEFAULT_CHUNK_OVERLAP = 30


def split_long_line(line: str, max_size: int) -> list[str]:
    """Split a long line into pieces containing at most max_size words."""
    words = line.split()

    if not words:
        return []

    return [
        " ".join(words[start:start + max_size])
        for start in range(0, len(words), max_size)
    ]


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """
    Convert extracted PDF pages into overlapping word-based chunks.

    Normal paragraphs and table rows are kept intact wherever possible.
    Each chunk retains its source and page metadata.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0:
        raise ValueError("overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    all_chunks = []

    for page in pages:
        source = page["source"]
        page_number = page["page_number"]
        text = page["text"]

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        expanded_lines = []

        for line in lines:
            expanded_lines.extend(
                split_long_line(line, chunk_size)
            )

        page_chunks = []
        current_lines = []
        current_words = 0

        for line in expanded_lines:
            line_word_count = len(line.split())

            if (
                current_lines
                and current_words + line_word_count > chunk_size
            ):
                page_chunks.append("\n".join(current_lines))

                # Retain trailing content for word-based overlap.
                overlap_lines = []
                overlap_words = 0

                for previous_line in reversed(current_lines):
                    previous_words = previous_line.split()
                    previous_count = len(previous_words)

                    if overlap_words + previous_count <= overlap:
                        overlap_lines.insert(0, previous_line)
                        overlap_words += previous_count
                    elif overlap_words == 0 and overlap > 0:
                        # Preserve approximately the requested overlap,
                        # even when the final line is longer than it.
                        overlap_lines.insert(
                            0,
                            " ".join(previous_words[-overlap:])
                        )
                        overlap_words = overlap
                        break
                    else:
                        break

                current_lines = overlap_lines
                current_words = overlap_words

                # Ensure the next line can fit.
                if current_words + line_word_count > chunk_size:
                    current_lines = []
                    current_words = 0

            current_lines.append(line)
            current_words += line_word_count

        if current_lines:
            page_chunks.append("\n".join(current_lines))

        for chunk_number, chunk_text in enumerate(
            page_chunks, start=1
        ):
            all_chunks.append({
                "chunk_id": f"{source}-p{page_number}-c{chunk_number}",
                "source": source,
                "page_number": page_number,
                "text": chunk_text,
            })

    return all_chunks


if __name__ == "__main__":
    from pathlib import Path
    from rag.parser import parse_pdf

    pdf_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "documents"
        / "Module_VI_Deep learning Models.pdf"
    )

    pages = parse_pdf(pdf_path)
    chunks = chunk_pages(pages)

    print(f"Pages extracted: {len(pages)}")
    print(f"Chunks generated: {len(chunks)}")

    for chunk in chunks[:5]:
        print("\n" + "=" * 60)
        print("Chunk ID:", chunk["chunk_id"])
        print("Page:", chunk["page_number"])
        print("Words:", len(chunk["text"].split()))
        print(chunk["text"][:500])