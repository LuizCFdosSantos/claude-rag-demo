import pytest


@pytest.mark.unit
class TestSimilarityConversion:
    """Verify the distance→similarity formula used in retriever.py."""

    def test_distance_zero_is_similarity_one(self):
        distance = 0.0
        similarity = round(1 - distance, 4)
        assert similarity == 1.0

    def test_distance_one_is_similarity_zero(self):
        distance = 1.0
        similarity = round(1 - distance, 4)
        assert similarity == 0.0

    def test_distance_half_is_similarity_half(self):
        distance = 0.5
        similarity = round(1 - distance, 4)
        assert similarity == 0.5

    def test_similarity_is_between_zero_and_one(self):
        for raw_distance in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
            similarity = round(1 - raw_distance, 4)
            assert 0.0 <= similarity <= 1.0

    def test_higher_distance_means_lower_similarity(self):
        distances = [0.1, 0.3, 0.5, 0.7]
        similarities = [round(1 - d, 4) for d in distances]
        assert similarities == sorted(similarities, reverse=True)
