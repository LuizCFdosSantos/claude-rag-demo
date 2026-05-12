import pytest
from unittest.mock import patch
import io


@pytest.mark.integration
class TestHealthEndpoint:
    async def test_health_returns_ok(self, api_client):
        response = await api_client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "healthy"}


@pytest.mark.integration
class TestIndexEndpoint:
    async def test_index_returns_chunk_count(self, api_client):
        with patch("main.index_documents", return_value=42):
            response = await api_client.post("/index")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "indexed"
        assert data["chunk_count"] == 42

    async def test_index_with_zero_chunks(self, api_client):
        with patch("main.index_documents", return_value=0):
            response = await api_client.post("/index")
        assert response.status_code == 200
        assert response.json()["chunk_count"] == 0


@pytest.mark.integration
class TestQueryEndpoint:
    async def test_query_returns_answer(self, api_client, sample_chunks_with_metadata, mock_claude_response):
        with patch("main.retrieve_relevant_chunks", return_value=sample_chunks_with_metadata), \
             patch("main.generate_answer", return_value={
                 "answer": "Python is a high-level programming language.",
                 "model": "claude-opus-4-7",
                 "input_tokens": 150,
                 "output_tokens": 20,
                 "retrieved_chunks": [],
             }):
            response = await api_client.post(
                "/query", json={"question": "What is Python?", "top_k": 3}
            )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "model" in data

    async def test_empty_question_returns_400(self, api_client):
        response = await api_client.post("/query", json={"question": "   "})
        assert response.status_code == 400
        assert "empty" in response.json()["detail"].lower()

    async def test_missing_question_returns_422(self, api_client):
        response = await api_client.post("/query", json={"top_k": 3})
        assert response.status_code == 422

    async def test_default_top_k_is_five(self, api_client, sample_chunks_with_metadata):
        captured = {}

        def mock_retrieve(query, top_k=5):
            captured["top_k"] = top_k
            return sample_chunks_with_metadata

        with patch("main.retrieve_relevant_chunks", side_effect=mock_retrieve), \
             patch("main.generate_answer", return_value={
                 "answer": "test", "model": "m", "input_tokens": 10,
                 "output_tokens": 5, "retrieved_chunks": []
             }):
            await api_client.post("/query", json={"question": "test?"})
        assert captured["top_k"] == 5


@pytest.mark.integration
class TestUploadEndpoint:
    async def test_upload_txt_file(self, api_client, tmp_path):
        with patch("main.DOCUMENTS_DIR", str(tmp_path)):
            response = await api_client.post(
                "/upload",
                files={"file": ("test.txt", io.BytesIO(b"Hello world"), "text/plain")},
            )
        assert response.status_code == 200
        assert response.json()["filename"] == "test.txt"
        assert (tmp_path / "test.txt").exists()

    async def test_upload_unsupported_extension_returns_400(self, api_client):
        response = await api_client.post(
            "/upload",
            files={"file": ("data.csv", io.BytesIO(b"a,b,c"), "text/csv")},
        )
        assert response.status_code == 400
        assert "Unsupported" in response.json()["detail"]
