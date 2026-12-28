"""Turn text into vectors using Sentence Transformers."""
import numpy as np

import config


class Embedder:
    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        # Imported here so that tests can run without loading the large library.
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        # Normalised vectors make the inner product equal to cosine similarity.
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")
