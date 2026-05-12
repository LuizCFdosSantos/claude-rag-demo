import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import patch

from rag.indexer import index_documents, chunk_text, load_document


@pytest.mark.integration
class TestIndexDocuments:
    def test_index_txt_documents(self, chroma_client):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "doc1.txt").write_text(
                "Python is a programming language. " * 20, encoding="utf-8"
            )
            (Path(tmpdir) / "doc2.txt").write_text(
                "Machine learning uses algorithms. " * 20, encoding="utf-8"
            )
            with patch("rag.indexer.get_chroma_client", return_value=chroma_client):
                count = index_documents(tmpdir)
            assert count > 0
            collection = chroma_client.get_collection("documents")
            assert collection.count() == count

    def test_index_md_documents(self, chroma_client):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "readme.md").write_text(
                "# Title\n\nSome content here. " * 15, encoding="utf-8"
            )
            with patch("rag.indexer.get_chroma_client", return_value=chroma_client):
                count = index_documents(tmpdir)
            assert count > 0

    def test_empty_directory_returns_zero(self, chroma_client):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("rag.indexer.get_chroma_client", return_value=chroma_client):
                count = index_documents(tmpdir)
            assert count == 0

    def test_unsupported_files_are_skipped(self, chroma_client):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "file.csv").write_text("a,b,c", encoding="utf-8")
            (Path(tmpdir) / "file.json").write_text("{}", encoding="utf-8")
            with patch("rag.indexer.get_chroma_client", return_value=chroma_client):
                count = index_documents(tmpdir)
            assert count == 0

    def test_reindex_replaces_old_data(self, chroma_client):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "doc.txt").write_text(
                "First version content. " * 30, encoding="utf-8"
            )
            with patch("rag.indexer.get_chroma_client", return_value=chroma_client):
                count1 = index_documents(tmpdir)
            (Path(tmpdir) / "doc.txt").write_text(
                "Second version with more words here today. " * 30, encoding="utf-8"
            )
            with patch("rag.indexer.get_chroma_client", return_value=chroma_client):
                count2 = index_documents(tmpdir)
            collection = chroma_client.get_collection("documents")
            assert collection.count() == count2

    def test_metadata_stored_correctly(self, chroma_client):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "myfile.txt").write_text(
                "Some test content here. " * 30, encoding="utf-8"
            )
            with patch("rag.indexer.get_chroma_client", return_value=chroma_client):
                index_documents(tmpdir)
            collection = chroma_client.get_collection("documents")
            results = collection.get(include=["metadatas"])
            sources = {m["source"] for m in results["metadatas"]}
            assert "myfile.txt" in sources


@pytest.mark.integration
class TestLoadDocument:
    def test_load_txt_file(self):
        with tempfile.NamedTemporaryFile(suffix=".txt", mode="w", delete=False, encoding="utf-8") as f:
            f.write("Hello from txt file.")
            tmp = f.name
        try:
            text = load_document(tmp)
            assert "Hello from txt file." in text
        finally:
            os.unlink(tmp)

    def test_load_md_file(self):
        with tempfile.NamedTemporaryFile(suffix=".md", mode="w", delete=False, encoding="utf-8") as f:
            f.write("# Heading\n\nParagraph text.")
            tmp = f.name
        try:
            text = load_document(tmp)
            assert "Heading" in text
        finally:
            os.unlink(tmp)

    def test_unsupported_extension_raises(self):
        with pytest.raises(ValueError, match="Unsupported file type"):
            load_document("document.csv")
