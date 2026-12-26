"""Project settings: file locations, model names, retrieval limits and the Gemini API key."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "index"

INDEX_PATH = INDEX_DIR / "medical_index.faiss"
METADATA_PATH = INDEX_DIR / "metadata.pkl"

# The dataset behind the shipped index.
EXTRACTION_DATASET_PATH = DATA_DIR / "extraction_results_final_1000.json"

# Files written by the offline pipeline. They never overwrite the shipped dataset.
OCR_RESULTS_PATH = DATA_DIR / "ocr_results.csv"
EXTRACTION_RESULTS_PATH = DATA_DIR / "extraction_results.json"

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"

# Number of documents that semantic search passes to the model.
TOP_K = 7

# Patient questions: every record is summarised, and the most relevant are sent in full.
# Full records per patient, by how many patients the question names (1, 2 or 3).
PATIENT_FULL_RECORDS = (10, 6, 4)
MAX_PATIENTS = len(PATIENT_FULL_RECORDS)
# Upper limit for everything placed in the prompt, in characters (about 6,000 tokens).
MAX_CONTEXT_CHARS = 24_000

API_KEY_NAME = "GEMINI_API_KEY"

DATASET_TITLE = "Noisy Medical Document Images (OCR)"
DATASET_AUTHOR = "Devkumar Patel"
DATASET_URL = "https://www.kaggle.com/datasets/devp1866/noisy-medical-document-images-ocr"
DATASET_LICENSE = "CC BY-SA 4.0"
DATASET_LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"


def get_api_key() -> str:
    """Return the key from the environment or the .env file, or "" if unset."""
    load_dotenv(ROOT / ".env")
    return os.getenv(API_KEY_NAME, "").strip()


def require_api_key() -> str:
    """Return the key, or stop a command-line script with a clear message."""
    key = get_api_key()
    if not key:
        raise SystemExit(f"{API_KEY_NAME} is not set. Copy .env.example to .env and add your key.")
    return key


def setup_logging() -> None:
    """Configure logging for the command-line scripts."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # The SDK's transport logs every request at INFO level.
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)
