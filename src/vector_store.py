
"""Hybrid search using FAISS and BM25 with Reciprocal Rank Fusion."""

import re

import faiss
from rank_bm25 import BM25Okapi

from src.text_chunker import Chunk


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "what", "which", "who", "when", "where", "why", "how",
    "of", "in", "on", "at", "to", "for", "from", "by",
    "and", "or", "but", "with", "about", "this", "that",
    "these", "those", "it", "its", "paper", "research",
    "do", "does", "did", "used", "use"
}


def tokenize(text: str) -> list[str]:
    """Tokenize text and remove common words."""
    words = re.findall(r"\b\w+\b", text.lower())
    return [word for word in words if word not in STOP_WORDS]


class VectorStore:
    def __init__(self, chunks: list[Chunk], embedder):
        if not chunks:
            raise ValueError("There are no chunks to index.")

        self.chunks = chunks

        # Build semantic search index.
        vectors = embedder.encode([c.text for c in chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

        # Build keyword search index.
        tokenized_chunks = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_chunks)

    @property
    def sources(self) -> list[str]:
        return list(dict.fromkeys(c.source for c in self.chunks))

    def search(
        self,
        query_vector,
        k: int,
        source: str | None = None
    ) -> list[tuple[Chunk, float]]:
        """Perform semantic search."""

        if source is not None:
            candidate_ids = [
                i for i, chunk in enumerate(self.chunks)
                if chunk.source == source
            ]
        else:
            candidate_ids = list(range(len(self.chunks)))

        if not candidate_ids:
            return []

        vectors = self.index.reconstruct_n(0, len(self.chunks))
        selected_vectors = vectors[candidate_ids]

        scores = (query_vector @ selected_vectors.T)[0]

        ranked = sorted(
            zip(candidate_ids, scores),
            key=lambda item: float(item[1]),
            reverse=True
        )

        return [
            (self.chunks[i], float(score))
            for i, score in ranked[:k]
        ]

    def hybrid_search(
        self,
        query: str,
        query_vector,
        k: int = 5,
        source: str | None = None,
        min_score: float = 0.15,
        rrf_constant: int = 60
    ) -> list[tuple[Chunk, float]]:
        """Combine semantic and keyword rankings using RRF."""

        if source is not None and source not in self.sources:
            return []

        candidate_count = min(
            len(self.chunks),
            max(k * 4, 20)
        )

        # Get semantic candidates.
        semantic_hits = self.search(
            query_vector,
            candidate_count,
            source=source
        )

        # Reject semantic matches below the minimum threshold.
        semantic_hits = [
            hit for hit in semantic_hits
            if hit[1] >= min_score
        ]

        # Get keyword candidates from the selected paper.
        query_tokens = tokenize(query)
        keyword_scores = self.bm25.get_scores(query_tokens)

        keyword_hits = [
            (self.chunks[i], float(keyword_scores[i]))
            for i in range(len(self.chunks))
            if (source is None or self.chunks[i].source == source)
            and keyword_scores[i] > 0
        ]

        keyword_hits.sort(
            key=lambda hit: hit[1],
            reverse=True
        )
        keyword_hits = keyword_hits[:candidate_count]

        # Return nothing if neither method finds evidence.
        if not semantic_hits and not keyword_hits:
            return []

        # Combine rankings using Reciprocal Rank Fusion.
        fused_scores = {}

        for ranked_hits in (semantic_hits, keyword_hits):
            for rank, (chunk, _) in enumerate(ranked_hits, start=1):
                key = id(chunk)
                fused_scores[key] = fused_scores.get(key, 0.0) + (
                    1.0 / (rrf_constant + rank)
                )

        chunk_lookup = {
            id(chunk): chunk for chunk in self.chunks
        }

        results = [
            (chunk_lookup[key], score)
            for key, score in fused_scores.items()
        ]

        results.sort(
            key=lambda hit: hit[1],
            reverse=True
        )

        return results[:k]
