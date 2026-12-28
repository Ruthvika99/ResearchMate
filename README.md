
# ResearchMate

Upload research papers (PDF), ask questions, compare papers, and check answers against the passages and pages they came from. Built with Retrieval-Augmented Generation (RAG).

## Features

- Multi-document question answering with source and page citations
- Follow-up questions using chat history within the session
- Comparison of 2 or 3 papers: objectives, methodology, findings, and limitations
- Evaluation using retrieval hit rate, mean reciprocal rank, answer similarity, and LLM-judged groundedness

## Architecture

![ResearchMate Architecture](assets/architecture.png)

## Tech Stack

| Component | Technology |
|---|---|
| Interface | Streamlit |
| PDF text extraction | pypdf |
| Text chunking | LangChain text splitters |
| Embeddings | Sentence Transformers (all-MiniLM-L6-v2) |
| Vector search | FAISS |
| Keyword search | BM25 |
| LLM | Groq API (openai/gpt-oss-120b by default) |

## Run Locally

Python 3.11 or 3.12 is recommended.

### 1. Clone the repository

```bash
git clone https://github.com/Ruthvika99/ResearchMate.git
cd ResearchMate
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

**Windows:**
```powershell
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements-dev.txt
```

### 4. Configure the API key

Create a `.env` file from the example.

**Windows:**
```powershell
copy .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

Add your Groq API key to the `.env` file:

```text
GROQ_API_KEY=your_groq_api_key_here
```

### 5. Run tests

```bash
pytest
```

### 6. Start the application

```bash
streamlit run app.py
```

## Evaluation

Use `data/eval_example.json` as a starting point. Add questions about your own papers with the correct source filename, PDF page number, and reference answer. Upload the JSON file in the Evaluation tab.

Similarity and groundedness are estimates, not guarantees of factual correctness. Review the generated answers and their sources.

## Limitations

- Scanned PDFs are not supported (OCR is not implemented).
- Tables, figures, and equations may be extracted poorly.
- Paper comparison uses retrieved passages rather than the entire paper.
- Citations identify retrieved passages but do not guarantee that every generated claim is correct.
- The index is held in memory and is lost when the session ends.
- Groq API usage is subject to rate limits.
