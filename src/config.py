"""Centralized configuration shared by every agent.

Keeping model names and limits here means a provider-side change (for example
Groq deprecating a model) is a one-line fix instead of a hunt through the code.
"""

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# --- API keys (placeholders live in .env.example) ---------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# --- LLM -------------------------------------------------------------------
# llama-3.3-70b-versatile was deprecated by Groq; gpt-oss-120b is the replacement.
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
LLM_TEMPERATURE = 0.2

# --- Background knowledge base ----------------------------------------------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # local, CPU-friendly sentence-transformers model
BACKGROUND_DOCS_DIR = PROJECT_ROOT / "data" / "background"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
CHROMA_COLLECTION = "background_kb"
MAX_CHUNK_CHARS = 800  # paragraphs longer than this get size-split
TOP_K_BACKGROUND = 3

# --- Live search -------------------------------------------------------------
MAX_SEARCH_RESULTS = 5

# --- Self-correction loop ----------------------------------------------------
MAX_RETRIES = 3  # 1 initial attempt + 3 retries = at most 4 attempts


def get_today_str() -> str:
    """Today's date as a readable string. The LLM has no sense of 'today' unless told."""
    return date.today().strftime("%B %d, %Y")


def has_api_keys() -> bool:
    placeholders = {"", "your_groq_api_key_here", "your_tavily_api_key_here"}
    return GROQ_API_KEY not in placeholders and TAVILY_API_KEY not in placeholders
