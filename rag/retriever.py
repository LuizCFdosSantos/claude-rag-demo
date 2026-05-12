from typing import Dict, List

from rag.chroma import get_chroma_client
from rag.indexer import EMBEDDING_MODEL


def retrieve_relevant_chunks(query: str, top_k: int = 5) -> List[Dict]:
    client = get_chroma_client()
    collection = client.get_collection("documents")
    query_embedding = EMBEDDING_MODEL.encode(
        [query],
        normalize_embeddings=True,
    ).tolist()[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    chunks = []
    for i in range(len(results["documents"][0])):
        chunks.append(
            {
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "distance": results["distances"][0][i],
                "similarity": round(1 - results["distances"][0][i], 4),
            }
        )
    return chunks
