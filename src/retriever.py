
"""Hybrid retrieval with query expansion, noise filtering and RRF."""

import re

import numpy as np

from src.vector_store import tokenize


# Questions about the paper as a whole.
OVERVIEW = re.compile(
    r"\b(objective|goal|aim|purpose|problem|motivation|"
    r"contribution|contributions|summary|summarize|"
    r"propose|proposed|about)\b",
    re.I
)

# Add terms commonly used in research papers.
EXPANSIONS = [
    (
        r"\b(objective|goal|aim|purpose|problem|motivation|contribution)\b",
        "abstract introduction we propose in this work"
    ),
    (
        r"\b(method|methodology|approach|architecture|model)\b",
        "model architecture training method proposed approach"
    ),
    (
        r"\b(result|finding|performance|evaluation)\b",
        "experiments results evaluation performance"
    ),
    (
        r"\b(limitation|limitations|future)\b",
        "limitations drawbacks conclusion future work"
    ),
]


def expand_query(question: str) -> str:
    """Add useful research-paper terminology to broad questions."""
    extra = []

    for pattern, words in EXPANSIONS:
        if re.search(pattern, question, re.I):
            extra.append(words)

    return " ".join([question] + extra)


def is_noise(text: str) -> bool:
    """Identify likely reference-list and visualization passages."""

    years = len(re.findall(r"\b(?:19|20)\d{2}[a-z]?\b", text))
    venues = len(
        re.findall(
            r"\barxiv\b|\bproceedings\b|\bconference\b|\bjournal\b",
            text,
            re.I
        )
    )

    plot_tokens = (
        text.count("<pad>") +
        text.count("<EOS>")
    )

    reference_like = years >= 3 and venues >= 2
    visualization_like = plot_tokens >= 3

    return reference_like or visualization_like


def retrieve(
    store,
    embedder,
    question: str,
    k: int = 5,
    min_score: float = 0.15,
    source: str | None = None
):
    """Retrieve evidence using semantic search, BM25 and RRF."""

    if not question.strip() or k <= 0:
        return []

    if source is not None and source not in store.sources:
        raise ValueError(f"Unknown paper: {source}")

    # Keep only chunks from the selected paper and remove likely noise.
    pool = [
        chunk
        for chunk in store.chunks
        if (source is None or chunk.source == source)
        and not is_noise(chunk.text)
    ]

    if not pool:
        return []

    # Expand the query for better matching.
    expanded_query = expand_query(question)

    # Reuse vectors already stored in the FAISS index.
    all_vectors = store.index.reconstruct_n(
        0,
        len(store.chunks)
    )

    chunk_positions = {
        id(chunk): i
        for i, chunk in enumerate(store.chunks)
    }

    pool_vectors = np.asarray([
        all_vectors[chunk_positions[id(chunk)]]
        for chunk in pool
    ], dtype="float32")

    query_vector = embedder.encode([expanded_query])[0]

    # Calculate semantic similarity.
    semantic_scores = pool_vectors @ query_vector

    semantic_order = np.argsort(-semantic_scores)

    semantic_hits = [
        (pool[i], float(semantic_scores[i]))
        for i in semantic_order
        if semantic_scores[i] >= min_score
    ]

    # Calculate keyword relevance using the existing BM25 index.
    query_tokens = tokenize(expanded_query)
    keyword_scores = store.bm25.get_scores(query_tokens)

    keyword_hits = [
        (chunk, float(keyword_scores[chunk_positions[id(chunk)]]))
        for chunk in pool
        if keyword_scores[chunk_positions[id(chunk)]] > 0
    ]

    keyword_hits.sort(
        key=lambda hit: hit[1],
        reverse=True
    )

    # Reject clearly unrelated questions.
    overview = bool(OVERVIEW.search(question))

    if not semantic_hits and not keyword_hits and not overview:
        return []

    # For overview questions, include opening passages as an
    # additional ranking signal, not as guaranteed evidence.
    opening_hits = []

    if overview:
        papers = list(dict.fromkeys(chunk.source for chunk in pool))

        for paper in papers:
            paper_chunks = [
                chunk for chunk in pool
                if chunk.source == paper
            ]

            opening_hits.extend(
                (chunk, 0.0)
                for chunk in paper_chunks[:2]
            )

    # Reciprocal Rank Fusion.
    rrf_constant = 60
    fused_scores = {}

    for ranked_hits in (
        semantic_hits,
        keyword_hits,
        opening_hits
    ):
        seen = set()

        for rank, (chunk, _) in enumerate(ranked_hits, start=1):
            key = id(chunk)

            if key in seen:
                continue

            seen.add(key)

            fused_scores[key] = fused_scores.get(key, 0.0) + (
                1.0 / (rrf_constant + rank)
            )

    chunk_lookup = {
        id(chunk): chunk
        for chunk in pool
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
