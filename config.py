"""
Central configuration for the PDI Agentic System.
"""

import os
from google.genai import types

# ---------- Paths ----------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
EVAL_RESULTS_DIR = os.path.join(PROJECT_ROOT, "evaluation", "results")

CHECKLIST_SCHEMA_PATH = os.path.join(DATA_DIR, "checklist_schema.json")
VEHICLES_PATH = os.path.join(DATA_DIR, "vehicles.json")
OBD_CODES_PATH = os.path.join(DATA_DIR, "obd_codes.json")
EVAL_LABELS_PATH = os.path.join(DATA_DIR, "evaluation_labels.json")

# ---------- Model backend ----------
OLLAMA_MODEL = "ollama_chat/qwen3:1.7b"

# Kept for backward compatibility
GROQ_MODEL = OLLAMA_MODEL
GEMINI_MODEL = OLLAMA_MODEL

# ---------- Retry config ----------
GEMINI_RETRY_CONFIG = None  # kept as a no-op for backward compatibility

# ---------- API keys ----------
def setup_api_keys(groq_key: str = None, google_key: str = None):
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
    except ImportError:
        pass  

    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
    if google_key:
        os.environ["GOOGLE_API_KEY"] = google_key

    missing = []
    if "GROQ_API_KEY" not in os.environ:
        missing.append("GROQ_API_KEY")
    if "GOOGLE_API_KEY" not in os.environ:
        missing.append("GOOGLE_API_KEY")

    if missing:
        print(f"⚠️  Missing environment variables: {missing}.")
        print("   Copy .env.example to .env and fill in your keys, or export them in your shell.")
    else:
        print("✅ API keys configured.")
