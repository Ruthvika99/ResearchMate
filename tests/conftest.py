import numpy as np
import pytest

WORDS = ["method", "result", "limitation", "cat"]


class FakeEmbedder:
    """Counts a few keywords, so tests need no model download."""
    def encode(self, texts):
        v = np.array([[t.lower().count(w) for w in WORDS] + [0.01] for t in texts], dtype="float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture
def embedder():
    return FakeEmbedder()
