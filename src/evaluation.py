
"""Measure retrieval and answer quality on a test dataset."""

import re

from src import prompt_templates as prompts
from src.llm_handler import NO_EVIDENCE
from src.retriever import retrieve


def retrieval_metrics(hits, expected_source: str, expected_page: int) -> dict:
    """Measure whether the expected source and page were retrieved."""
    for rank, (chunk, _) in enumerate(hits, start=1):
        if chunk.source == expected_source and chunk.page == expected_page:
            return {
                "hit": 1,
                "reciprocal_rank": 1 / rank
            }

    return {
        "hit": 0,
        "reciprocal_rank": 0.0
    }


def answer_similarity(embedder, answer: str, reference: str) -> float:
    """Estimate semantic similarity, not factual correctness."""
    a, b = embedder.encode([answer, reference])
    return float(a @ b)


def groundedness(llm, answer: str, hits) -> float | None:
    """Estimate how much of an answer is supported by retrieved evidence."""
    if not hits or answer == NO_EVIDENCE:
        return None

    reply = llm.complete(
        prompts.JUDGE.format(
            context=prompts.format_context(hits),
            answer=answer
        ),
        system="You are a strict fact checker.",
        max_tokens=1000
    )

    match = re.fullmatch(r"\s*(0(\.\d+)?|1(\.0+)?)\s*", reply)

    return float(match.group(1)) if match else None


def evaluate(cases: list[dict], store, embedder, llm) -> list[dict]:
    """Evaluate retrieval and answer quality for each test case."""
    rows = []

    for case in cases:
        hits = retrieve(
            store,
            embedder,
            case["question"],
            source=case["source"]
        )

        answer = llm.answer(case["question"], hits)

        rows.append({
            "question": case["question"],
            "answer": answer,
            **retrieval_metrics(
                hits,
                case["source"],
                case["page"]
            ),
            "top_score": round(hits[0][1], 3) if hits else 0.0,
            "similarity": round(
                answer_similarity(
                    embedder,
                    answer,
                    case["reference_answer"]
                ),
                3
            ),
            "groundedness": groundedness(llm, answer, hits),
        })

    return rows
