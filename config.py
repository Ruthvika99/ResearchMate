"""All settings in one place. Values can be overridden in the .env file."""
import os

from dotenv import load_dotenv

load_dotenv()

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# The embedding model reads about 256 tokens, so chunks are kept short.
CHUNK_SIZE = 900        # characters
CHUNK_OVERLAP = 150

TOP_K = 5
MIN_SCORE = 0.15        # cosine similarity below this counts as "no evidence"

MAX_FILES = 5
MAX_FILE_MB = 20
MAX_COMPARE_PAPERS = 3
COMPARE_CHUNK_BUDGET = 12   # total chunks sent to the LLM in a comparison
