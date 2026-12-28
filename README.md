# ResearchMate

Upload research papers (PDF), ask questions, compare papers, and check every answer against the passage and page it came from. Built with Retrieval-Augmented Generation (RAG).

## Features
- Multi-document question answering with source and page citations
- Follow-up questions using the chat history of the session
- Comparison of 2 or 3 papers: objectives, methodology, findings, limitations
- Evaluation: retrieval hit rate, mean reciprocal rank, similarity to a reference answer, LLM-judged groundedness

## Architecture
![Architecture](assets/architecture.png)

| Part | Tool |
|---|---|
| Interface | Streamlit |
| PDF text | pypdf |
| Chunking | LangChain text splitters |
| Embeddings | Sentence Transformers (all-MiniLM-L6-v2) |
| Vector search | FAISS (cosine similarity) |
| LLM | Groq API (openai/gpt-oss-120b by default) |

## Run locally (Python 3.11 or 3.12 recommended)
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements-dev.txt
copy .env.example .env          # macOS / Linux: cp .env.example .env
```
Put your Groq API key in `.env`, then:
```bash
pytest
streamlit run app.py
```

## Evaluation
Copy `data/eval_example.json`, write questions about your own papers with the correct file name, PDF page and reference answer, then upload it in the Evaluation tab. Similarity and groundedness are estimates, so read the answers too.

## Limitations
- Scanned PDFs are not supported (no OCR)
- Tables, figures and equations may be extracted poorly
- Comparison uses the retrieved passages, not the whole paper
- A citation shows which passage the model used; it does not guarantee the claim is correct
- The index is held in memory and lost when the session ends
- Free Groq API accounts have rate limits
