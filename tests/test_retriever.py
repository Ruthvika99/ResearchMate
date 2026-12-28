from src.evaluation import retrieval_metrics
from src.paper_comparison import gather_evidence
from src.retriever import retrieve
from src.text_chunker import Chunk
from src.vector_store import VectorStore

CHUNKS = [
    Chunk("a.pdf", 1, "method method"),
    Chunk("a.pdf", 2, "result result"),
    Chunk("b.pdf", 1, "method and result"),
    Chunk("b.pdf", 3, "limitation"),
]


def test_best_match_comes_first(embedder):
    hits = retrieve(VectorStore(CHUNKS, embedder), embedder, "which method?")
    assert (hits[0][0].source, hits[0][0].page) == ("a.pdf", 1)
    assert retrieval_metrics(hits, "a.pdf", 1) == {"hit": 1, "reciprocal_rank": 1.0}


def test_irrelevant_question_returns_nothing(embedder):
    assert retrieve(VectorStore(CHUNKS, embedder), embedder, "cat", min_score=0.5) == []


def test_comparison_covers_every_paper(embedder):
    hits = gather_evidence(VectorStore(CHUNKS, embedder), embedder, ["a.pdf", "b.pdf"])
    assert {c.source for c, _ in hits} == {"a.pdf", "b.pdf"}
    assert len(hits) == len({id(c) for c, _ in hits})
