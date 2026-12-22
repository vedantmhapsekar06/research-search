"""Settings, read once from the environment (and .env if present)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("RESEARCH_SEARCH_DATA") or ROOT / "data")  # hosts may pass a setting that is empty
DATA_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIST = ROOT / "frontend" / "dist"
BENCHMARK_FILE = ROOT / "evaluation" / "results.json"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_FAST_MODEL = os.getenv("GROQ_FAST_MODEL") or "openai/gpt-oss-20b"
GROQ_SMART_MODEL = os.getenv("GROQ_SMART_MODEL") or "openai/gpt-oss-120b"
OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY", "").strip()

# The usability study has no pages in the app, so its endpoints stay off unless someone is running it.
STUDY_ENABLED = os.getenv("ENABLE_STUDY", "") == "1"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# Weight of meaning (dense) against exact words (BM25) in the final ranking.
# Chosen on the NFCorpus dev split by evaluation/benchmark.py, never on test.
DENSE_WEIGHT = 0.7
