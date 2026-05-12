from typing import Dict, List

import anthropic

client = anthropic.Anthropic()

SYSTEM_PROMPT = """You are a precise, helpful assistant that answers questions \
based strictly on the provided context documents.

Rules:
1. Answer ONLY based on the provided context
2. If the context does not contain sufficient information, respond with:
   "I cannot find sufficient information in the provided documents."
3. Do not blend context with prior knowledge
4. Indicate which source supports your answer when possible
5. Be concise and direct"""


def build_prompt(query: str, chunks: List[Dict]) -> str:
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Source {i}: {chunk['source']} | Relevance: {chunk['similarity']:.2f}]\n"
            f"{chunk['text']}"
        )
    context_str = "\n\n---\n\n".join(context_parts)
    return f"""Here are the relevant document excerpts:

{context_str}

---

Question: {query}

Please answer based strictly on the context provided above."""


def generate_answer(query: str, chunks: List[Dict]) -> Dict:
    message = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": build_prompt(query, chunks)}],
    )
    return {
        "answer": message.content[0].text,
        "model": message.model,
        "input_tokens": message.usage.input_tokens,
        "output_tokens": message.usage.output_tokens,
        "retrieved_chunks": [
            {
                "source": c["source"],
                "similarity": c["similarity"],
                "text_preview": c["text"][:200] + "...",
            }
            for c in chunks
        ],
    }
