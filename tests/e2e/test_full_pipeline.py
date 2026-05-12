import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch

from rag.indexer import index_documents
from rag.retriever import retrieve_relevant_chunks
from rag.generator import generate_answer


@pytest.mark.e2e
class TestFullPipeline:
    """
    End-to-end tests that exercise the complete pipeline with real components.
    Requires ANTHROPIC_API_KEY environment variable to be set.
    The LLM call is mocked to avoid API costs during automated runs.
    """

    def test_index_retrieve_generate(self, chroma_client, mock_claude_response):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "python.txt").write_text(
                "Python is a high-level, general-purpose programming language. "
                "It was created by Guido van Rossum and first released in 1991. "
                "Python's design philosophy emphasizes code readability. "
                "It supports multiple programming paradigms. " * 10,
                encoding="utf-8",
            )
            with patch("rag.indexer.get_chroma_client", return_value=chroma_client):
                chunk_count = index_documents(tmpdir)

            assert chunk_count > 0

            with patch("rag.retriever.get_chroma_client", return_value=chroma_client):
                chunks = retrieve_relevant_chunks("Who created Python?", top_k=3)

            assert len(chunks) > 0
            assert all("source" in c for c in chunks)
            assert all(0.0 <= c["similarity"] <= 1.0 for c in chunks)

            with patch("rag.generator.client") as mock_client:
                mock_client.messages.create.return_value = mock_claude_response
                result = generate_answer("Who created Python?", chunks)

            assert "answer" in result
            assert result["input_tokens"] > 0
            assert len(result["retrieved_chunks"]) > 0

    def test_pipeline_with_no_relevant_context(self, chroma_client, mock_claude_response):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "cooking.txt").write_text(
                "Pasta is cooked in boiling water. Add salt for flavour. "
                "Stir occasionally to prevent sticking. " * 10,
                encoding="utf-8",
            )
            with patch("rag.indexer.get_chroma_client", return_value=chroma_client):
                index_documents(tmpdir)

            with patch("rag.retriever.get_chroma_client", return_value=chroma_client):
                chunks = retrieve_relevant_chunks("What is quantum physics?", top_k=3)

            # Chunks will be returned (nearest neighbours), but similarity will be low
            assert isinstance(chunks, list)

    def test_retrieved_chunks_ordered_by_similarity(self, chroma_client):
        with tempfile.TemporaryDirectory() as tmpdir:
            docs = [
                ("doc1.txt", "Python is a programming language used for software development. " * 10),
                ("doc2.txt", "JavaScript runs in the browser and is used for web development. " * 10),
                ("doc3.txt", "Rust is a systems programming language focused on safety. " * 10),
            ]
            for name, content in docs:
                (Path(tmpdir) / name).write_text(content, encoding="utf-8")

            with patch("rag.indexer.get_chroma_client", return_value=chroma_client):
                index_documents(tmpdir)

            with patch("rag.retriever.get_chroma_client", return_value=chroma_client):
                chunks = retrieve_relevant_chunks("Python software programming", top_k=3)

            similarities = [c["similarity"] for c in chunks]
            assert similarities == sorted(similarities, reverse=True)
