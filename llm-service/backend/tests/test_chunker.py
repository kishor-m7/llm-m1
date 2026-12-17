import pytest

from rag.chunker import chunk_pages


def sample_pages():
    return [
        {
            "source": "sample.pdf",
            "page_number": 1,
            "text": (
                "Artificial Intelligence\n"
                "Machine Learning\n"
                "Deep Learning\n"
                "Neural Networks\n"
            ),
        }
    ]


def test_chunk_generation():
    chunks = chunk_pages(
        sample_pages(),
        chunk_size=3,
        overlap=1,
    )

    assert len(chunks) > 0


def test_chunk_metadata():
    chunks = chunk_pages(sample_pages())

    for chunk in chunks:
        assert "chunk_id" in chunk
        assert "source" in chunk
        assert "page_number" in chunk
        assert "text" in chunk


def test_source_and_page_preserved():
    chunks = chunk_pages(sample_pages())

    for chunk in chunks:
        assert chunk["source"] == "sample.pdf"
        assert chunk["page_number"] == 1


def test_chunk_word_limit():
    chunks = chunk_pages(
        sample_pages(),
        chunk_size=3,
        overlap=1,
    )

    for chunk in chunks:
        assert len(chunk["text"].split()) <= 3


def test_overlap_is_preserved():
    chunks = chunk_pages(
        sample_pages(),
        chunk_size=3,
        overlap=1,
    )

    assert len(chunks) >= 2

    first_words = set(chunks[0]["text"].split())
    second_words = set(chunks[1]["text"].split())

    assert first_words.intersection(second_words)


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_pages(sample_pages(), chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_pages(
            sample_pages(),
            chunk_size=100,
            overlap=100,
        )


def test_empty_page():
    pages = [
        {
            "source": "empty.pdf",
            "page_number": 1,
            "text": "",
        }
    ]

    chunks = chunk_pages(pages)

    assert chunks == []


def test_long_line():
    pages = [
        {
            "source": "sample.pdf",
            "page_number": 1,
            "text": " ".join(["word"] * 250),
        }
    ]

    chunks = chunk_pages(
        pages,
        chunk_size=100,
        overlap=20,
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert len(chunk["text"].split()) <= 100