
"""ResearchMate: Streamlit interface."""
import hashlib
import json
import re

import streamlit as st

import config
from src.document_loader import DocumentError, load_pdf
from src.embeddings import Embedder
from src.evaluation import evaluate
from src.llm_handler import LLMError, LLMHandler
from src.paper_comparison import compare_papers
from src.retriever import retrieve
from src.text_chunker import chunk_pages
from src.vector_store import VectorStore

st.set_page_config(page_title="ResearchMate", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding model (first run downloads it)...")
def get_embedder():
    return Embedder()


def get_llm():
    try:                                   # Streamlit Cloud keeps keys in st.secrets
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:                      # no secrets file when running locally
        key = None
    return LLMHandler(api_key=key)


def show_sources(hits):
    if not hits:
        return
    with st.expander(f"Sources ({len(hits)} passages retrieved)"):
        for n, (chunk, score) in enumerate(hits, start=1):
            st.markdown(
                f"**[S{n}]** {chunk.source}, page {chunk.page} · rank score {score:.3f}"
            )
            st.text(chunk.text)


def build_index(files):
    chunks, problems = [], []
    seen = set()
    for file in files:
        if file.name in seen:
            problems.append(f"{file.name}: two files have this name; only the first was used.")
            continue
        seen.add(file.name)
        try:
            chunks += chunk_pages(load_pdf(file.name, file.getvalue()))
        except DocumentError as error:
            problems.append(str(error))
    store = VectorStore(chunks, get_embedder()) if chunks else None
    return store, problems


st.title("📚 ResearchMate")
st.caption("Ask questions about research papers and check every answer against its source.")

with st.sidebar:
    st.header("Upload papers")
    files = st.file_uploader(
        f"Up to {config.MAX_FILES} PDFs",
        type="pdf",
        accept_multiple_files=True
    )
    if len(files) > config.MAX_FILES:
        st.warning(f"Only the first {config.MAX_FILES} files are used.")
        files = files[:config.MAX_FILES]

    signature = tuple(hashlib.sha256(f.getvalue()).hexdigest() + f.name for f in files)
    if signature != st.session_state.get("signature"):
        with st.spinner("Reading and indexing..."):
            st.session_state.store, st.session_state.problems = build_index(files)
        st.session_state.signature = signature
        st.session_state.messages = []
        st.session_state.pop("comparison", None)
        st.session_state.pop("evaluation", None)

    for problem in st.session_state.get("problems", []):
        st.error(problem)

    store = st.session_state.get("store")

    if store:
        st.success(f"{len(store.sources)} paper(s), {len(store.chunks)} chunks indexed")

    if st.button("Clear chat"):
        st.session_state.messages = []

if not store:
    st.info("Upload at least one PDF to begin.")
    st.stop()

chat_tab, compare_tab, eval_tab = st.tabs(["Chat", "Compare papers", "Evaluation"])

with chat_tab:
    selected_paper = st.selectbox(
        "Search in",
        ["All papers"] + store.sources,
        key="chat_paper"
    )

    source = None if selected_paper == "All papers" else selected_paper

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            show_sources(message.get("hits"))

    with st.form("ask", clear_on_submit=True):
        question = st.text_input("Ask a question about your papers")
        asked = st.form_submit_button("Ask")

    vague = (
        asked
        and source is None
        and len(store.sources) > 1
        and bool(re.search(r"\bthis (paper|work)\b", question, re.I))
    )

    if vague:
        st.warning("Please select which paper you mean.")

    elif asked and question.strip():
        try:
            llm = get_llm()
            with st.spinner("Searching and answering..."):
                full_question = llm.standalone_question(
                    question, st.session_state.messages
                )
                hits = retrieve(
                    store,
                    get_embedder(),
                    full_question,
                    source=source
                )
                answer = llm.answer(full_question, hits)

            st.session_state.messages += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer, "hits": hits},
            ]
            st.rerun()

        except LLMError as error:
            st.error(str(error))

with compare_tab:
    papers = st.multiselect(
        "Choose papers",
        store.sources,
        max_selections=config.MAX_COMPARE_PAPERS
    )

    if st.button("Compare", disabled=len(papers) < 2):
        try:
            with st.spinner("Comparing..."):
                st.session_state.comparison = compare_papers(
                    store, get_embedder(), get_llm(), papers
                )
        except LLMError as error:
            st.error(str(error))

    if "comparison" in st.session_state:
        text, hits = st.session_state.comparison
        st.markdown(text)
        show_sources(hits)

with eval_tab:
    st.write("Upload a JSON file of test questions. See `data/eval_example.json` for the format.")
    case_file = st.file_uploader("Test questions", type="json")

    if case_file and st.button("Run evaluation"):
        try:
            cases = json.loads(case_file.getvalue())
            with st.spinner("Evaluating..."):
                st.session_state.evaluation = evaluate(
                    cases, store, get_embedder(), get_llm()
                )
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            st.error(f"The test file is not in the expected format: {error}")
        except LLMError as error:
            st.error(str(error))

    rows = st.session_state.get("evaluation")

    if rows:
        left, right = st.columns(2)
        left.metric(
            "Retrieval hit rate",
            f"{sum(r['hit'] for r in rows) / len(rows):.0%}"
        )
        right.metric(
            "Mean reciprocal rank",
            f"{sum(r['reciprocal_rank'] for r in rows) / len(rows):.2f}"
        )
        st.dataframe(rows)
