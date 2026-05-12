import pytest
from rag.generator import build_prompt, SYSTEM_PROMPT


@pytest.mark.unit
class TestBuildPrompt:
    def test_prompt_contains_question(self, sample_chunks_with_metadata):
        question = "What is Python?"
        prompt = build_prompt(question, sample_chunks_with_metadata)
        assert question in prompt

    def test_prompt_contains_source_names(self, sample_chunks_with_metadata):
        prompt = build_prompt("test?", sample_chunks_with_metadata)
        assert "python_intro.txt" in prompt
        assert "python_advanced.txt" in prompt

    def test_prompt_contains_chunk_text(self, sample_chunks_with_metadata):
        prompt = build_prompt("test?", sample_chunks_with_metadata)
        for chunk in sample_chunks_with_metadata:
            assert chunk["text"] in prompt

    def test_prompt_contains_similarity_scores(self, sample_chunks_with_metadata):
        prompt = build_prompt("test?", sample_chunks_with_metadata)
        assert "0.90" in prompt
        assert "0.80" in prompt
        assert "0.70" in prompt

    def test_prompt_with_empty_chunks(self):
        prompt = build_prompt("What is Python?", [])
        assert "What is Python?" in prompt
        assert "---" in prompt

    def test_system_prompt_contains_rules(self):
        assert "Answer ONLY based on the provided context" in SYSTEM_PROMPT
        assert "I cannot find sufficient information" in SYSTEM_PROMPT

    def test_sources_numbered_sequentially(self, sample_chunks_with_metadata):
        prompt = build_prompt("test?", sample_chunks_with_metadata)
        assert "[Source 1:" in prompt
        assert "[Source 2:" in prompt
        assert "[Source 3:" in prompt
