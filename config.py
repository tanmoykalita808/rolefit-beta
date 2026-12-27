"""Centralized environment and path configuration."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _resolve_path(env_var: str, default: str) -> Path:
    raw = os.getenv(env_var, default).strip()
    path = Path(raw)
    return path if path.is_absolute() else (BASE_DIR / path)


DATA_DIR = BASE_DIR / "data"
TEMPLATES_DIR = BASE_DIR / "templates"
OUTPUT_DIR = BASE_DIR / "output"
MASTER_DATA_PATH = DATA_DIR / "master_data.json"
SAMPLE_MASTER_DATA_PATH = DATA_DIR / "master_data.sample.json"
RESUME_TEMPLATE_NAME = os.getenv("RESUME_TEMPLATE_NAME", "resume_ats.tex").strip() or "resume_ats.tex"

HOSTED_MODE = os.getenv("HOSTED_MODE", "false").lower() in ("1", "true", "yes", "on")
_default_hosted_root = "/tmp/rolefit_out" if os.name != "nt" else str(Path(tempfile.gettempdir()) / "rolefit_out")
HOSTED_OUTPUT_ROOT = Path(os.getenv("HOSTED_OUTPUT_ROOT", _default_hosted_root))

DB_PATH = _resolve_path("DB_PATH", "outreach.db")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
BETA_GEMINI_API_KEY = os.getenv("BETA_GEMINI_API_KEY", "").strip()
FREE_BETA_MODEL = "gemini-3.5-flash-lite"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", FREE_BETA_MODEL).strip() or FREE_BETA_MODEL
_raw_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.5-flash,gemini-3.1-flash-lite")
GEMINI_FALLBACK_MODELS = [m.strip() for m in _raw_fallbacks.split(",") if m.strip()]

JINA_READER_BASE = os.getenv("JINA_READER_BASE", "https://r.jina.ai/").strip().rstrip("/") + "/"
JINA_API_KEY = os.getenv("JINA_API_KEY", "").strip()
SCRAPE_TIMEOUT = int(os.getenv("SCRAPE_TIMEOUT", "25"))
SCRAPE_MAX_CHARS = int(os.getenv("SCRAPE_MAX_CHARS", "18000"))

TECTONIC_BIN = os.getenv("TECTONIC_BIN", "tectonic").strip() or "tectonic"
TECTONIC_TIMEOUT = int(os.getenv("TECTONIC_TIMEOUT", "60"))

GMAIL_CREDENTIALS_FILE = _resolve_path("GMAIL_CREDENTIALS_FILE", "credentials.json")
GMAIL_TOKEN_FILE = _resolve_path("GMAIL_TOKEN_FILE", "token.json")
# Narrowest scope supporting Gmail Draft creation; app code strictly never sends.
GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.compose"]

FLASK_SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "dev-local-rolefit-secret").strip()
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "true").lower() in ("1", "true", "yes", "on")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))


def ensure_directories() -> None:
    """Create runtime directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if HOSTED_MODE:
        HOSTED_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    else:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
