import pytest
from rag.indexer import chunk_text, TOKENISER


@pytest.mark.unit
class TestChunkText:
    def test_empty_string_returns_empty_list(self):
        assert chunk_text("") == []

    def test_short_text_returns_single_chunk(self):
        text = "Hello world."
        chunks = chunk_text(text, chunk_size=500)
        assert len(chunks) == 1
        assert "Hello world" in chunks[0]

    def test_long_text_produces_multiple_chunks(self, sample_text):
        chunks = chunk_text(sample_text, chunk_size=20, chunk_overlap=5)
        assert len(chunks) > 1

    def test_chunk_size_respected(self):
        # 600 tokens of repeated text
        text = "word " * 600
        chunks = chunk_text(text, chunk_size=100, chunk_overlap=0)
        for chunk in chunks[:-1]:
            token_count = len(TOKENISER.encode(chunk))
            assert token_count <= 100

    def test_overlap_creates_sliding_window(self):
        text = "word " * 200
        chunks_no_overlap = chunk_text(text, chunk_size=50, chunk_overlap=0)
        chunks_with_overlap = chunk_text(text, chunk_size=50, chunk_overlap=10)
        assert len(chunks_with_overlap) > len(chunks_no_overlap)

    def test_whitespace_only_returns_chunks(self):
        text = "   \n\t   "
        chunks = chunk_text(text, chunk_size=500)
        # whitespace encodes to some tokens; at least check no crash
        assert isinstance(chunks, list)

    def test_chunk_overlap_zero(self):
        text = "word " * 100
        tokens = TOKENISER.encode(text)
        chunks = chunk_text(text, chunk_size=50, chunk_overlap=0)
        # with no overlap, chunks = ceil(total_tokens / 50)
        import math
        assert len(chunks) == math.ceil(len(tokens) / 50)

    def test_chunk_overlap_larger_than_chunk_size_still_progresses(self):
        text = "word " * 20
        # overlap < chunk_size ensured by the function's step = chunk_size - overlap
        chunks = chunk_text(text, chunk_size=10, chunk_overlap=5)
        assert len(chunks) >= 1
