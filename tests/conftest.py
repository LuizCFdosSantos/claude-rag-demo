import pytest
import chromadb
from httpx import AsyncClient, ASGITransport
from sentence_transformers import SentenceTransformer
from unittest.mock import MagicMock

from main import app


@pytest.fixture
def sample_text():
    return (
        "Python is a high-level, general-purpose programming language. "
        "Its design philosophy emphasizes code readability with the use of significant indentation. "
        "Python is dynamically typed and garbage-collected. "
        "It supports multiple programming paradigms, including structured, "
        "object-oriented and functional programming."
    )


@pytest.fixture
def sample_chunks():
    return [
        "Python is a high-level, general-purpose programming language.",
        "Its design philosophy emphasizes code readability.",
        "Python is dynamically typed and garbage-collected.",
    ]


@pytest.fixture
def sample_chunks_with_metadata():
    return [
        {
            "text": "Python is a high-level, general-purpose programming language.",
            "source": "python_intro.txt",
            "distance": 0.1,
            "similarity": 0.9,
        },
        {
            "text": "Its design philosophy emphasizes code readability.",
            "source": "python_intro.txt",
            "distance": 0.2,
            "similarity": 0.8,
        },
        {
            "text": "Python is dynamically typed and garbage-collected.",
            "source": "python_advanced.txt",
            "distance": 0.3,
            "similarity": 0.7,
        },
    ]


@pytest.fixture
def chroma_client():
    return chromadb.EphemeralClient()


@pytest.fixture
def chroma_collection(chroma_client):
    try:
        chroma_client.delete_collection("documents")
    except Exception:
        pass
    return chroma_client.create_collection(
        name="documents",
        metadata={"hnsw:space": "cosine"},
    )


@pytest.fixture(scope="session")
def embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@pytest.fixture
def mock_claude_response():
    mock = MagicMock()
    mock.content = [MagicMock(text="Python is a high-level programming language.")]
    mock.model = "claude-opus-4-7"
    mock.usage = MagicMock(input_tokens=150, output_tokens=20)
    return mock


@pytest.fixture
async def api_client():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client
