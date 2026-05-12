import pytest
from unittest.mock import patch

from rag.retriever import retrieve_relevant_chunks


@pytest.mark.integration
class TestRetrieveRelevantChunks:
    def _populate_collection(self, collection, embedding_model):
        docs = [
            "Python is a high-level programming language known for readability.",
            "Machine learning is a subset of artificial intelligence.",
            "FastAPI is a modern web framework for building APIs with Python.",
            "Docker containers package applications with their dependencies.",
            "ChromaDB is an open-source vector database for embeddings.",
        ]
        embeddings = embedding_model.encode(
            docs, normalize_embeddings=True
        ).tolist()
        collection.add(
            embeddings=embeddings,
            documents=docs,
            metadatas=[{"source": f"doc{i}.txt"} for i in range(len(docs))],
            ids=[f"chunk_{i}" for i in range(len(docs))],
        )

    def test_returns_top_k_results(self, chroma_client, chroma_collection, embedding_model):
        self._populate_collection(chroma_collection, embedding_model)
        with patch("rag.retriever.get_chroma_client", return_value=chroma_client):
            results = retrieve_relevant_chunks("Python programming", top_k=3)
        assert len(results) == 3

    def test_result_structure(self, chroma_client, chroma_collection, embedding_model):
        self._populate_collection(chroma_collection, embedding_model)
        with patch("rag.retriever.get_chroma_client", return_value=chroma_client):
            results = retrieve_relevant_chunks("Python programming", top_k=1)
        result = results[0]
        assert "text" in result
        assert "source" in result
        assert "distance" in result
        assert "similarity" in result

    def test_similarity_is_complement_of_distance(self, chroma_client, chroma_collection, embedding_model):
        self._populate_collection(chroma_collection, embedding_model)
        with patch("rag.retriever.get_chroma_client", return_value=chroma_client):
            results = retrieve_relevant_chunks("Python programming", top_k=2)
        for r in results:
            assert abs(r["similarity"] - round(1 - r["distance"], 4)) < 1e-3

    def test_relevant_document_ranks_first(self, chroma_client, chroma_collection, embedding_model):
        self._populate_collection(chroma_collection, embedding_model)
        with patch("rag.retriever.get_chroma_client", return_value=chroma_client):
            results = retrieve_relevant_chunks("Python programming language", top_k=5)
        top_result = results[0]
        assert "Python" in top_result["text"] or "python" in top_result["text"].lower()

    def test_similarity_between_zero_and_one(self, chroma_client, chroma_collection, embedding_model):
        self._populate_collection(chroma_collection, embedding_model)
        with patch("rag.retriever.get_chroma_client", return_value=chroma_client):
            results = retrieve_relevant_chunks("machine learning AI", top_k=5)
        for r in results:
            assert 0.0 <= r["similarity"] <= 1.0
