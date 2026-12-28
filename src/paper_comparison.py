"""Compare papers by retrieving the same aspects from each one."""
import config
from src import prompt_templates as prompts

ASPECTS = [
    "research objective and aim of the paper",
    "methodology, models and datasets used",
    "main results and findings",
    "limitations and future work",
]


def gather_evidence(store, embedder, papers: list[str]):
    per_paper = config.COMPARE_CHUNK_BUDGET // len(papers)
    vectors = [embedder.encode([a]) for a in ASPECTS]
    evidence = []
    for paper in papers:
        ranked = [store.search(v, per_paper, source=paper) for v in vectors]
        chosen = {}
        # Take the best chunk for each aspect first, then second best, and so on.
        for rank in range(per_paper):
            for hits in ranked:
                if rank < len(hits) and len(chosen) < per_paper:
                    chosen.setdefault(id(hits[rank][0]), hits[rank])
        evidence.extend(chosen.values())
    return evidence


def compare_papers(store, embedder, llm, papers: list[str]):
    if not 2 <= len(papers) <= config.MAX_COMPARE_PAPERS:
        raise ValueError(f"Choose 2 to {config.MAX_COMPARE_PAPERS} papers.")
    hits = gather_evidence(store, embedder, papers)
    prompt = prompts.COMPARE.format(context=prompts.format_context(hits), papers=", ".join(papers))
    return llm.complete(prompt), hits
