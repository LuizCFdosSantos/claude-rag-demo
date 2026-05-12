import os
import chromadb
from chromadb.config import Settings


def get_chroma_client():
    if os.getenv("ENVIRONMENT") == "production":
        return chromadb.HttpClient(
            host=os.getenv("CHROMA_HOST", "chromadb"),
            port=int(os.getenv("CHROMA_PORT", "8001")),
        )
    return chromadb.PersistentClient(
        path="chroma_db",
        settings=Settings(anonymized_telemetry=False),
    )
