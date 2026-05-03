"""
config.py — Centralized environment & configuration management.

All secrets are loaded from a `.env` file via python-dotenv.
The application will fail fast with a clear error message if
required keys are missing, enforcing secure execution.
"""

import os
from dotenv import load_dotenv

# ── Load .env file ──────────────────────────────────────────────
load_dotenv()


def get_groq_api_key() -> str:
    """
    Return the Groq API key from the environment.
    Raises ValueError with setup instructions if missing.
    """
    key = os.getenv("GROQ_API_KEY")
    if not key or key == "your_groq_api_key_here":
        raise ValueError(
            "\n╔══════════════════════════════════════════════════╗\n"
            "║  GROQ_API_KEY is not configured!                 ║\n"
            "╠══════════════════════════════════════════════════╣\n"
            "║  1. Copy the template:  cp .env.example .env     ║\n"
            "║  2. Open .env and paste your API key              ║\n"
            "║  3. Re-run the application                        ║\n"
            "╚══════════════════════════════════════════════════╝"
        )
    return key


# ── Model & Path Defaults ───────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
LLM_MODEL: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
FAISS_INDEX_PATH: str = os.getenv("FAISS_INDEX_PATH", "faiss_index")
RESUME_CSV_PATH: str = os.getenv("RESUME_CSV_PATH", "Resume.csv")
JOB_CSV_PATH: str = os.getenv("JOB_CSV_PATH", "job_dataset.csv")
TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "10"))
