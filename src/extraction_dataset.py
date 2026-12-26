"""Pipeline step 2: extract structured fields from the OCR text.

Usage: python -m src.extraction_dataset
"""

import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd
from google import genai
from tqdm import tqdm

from src.config import EXTRACTION_RESULTS_PATH, OCR_RESULTS_PATH, require_api_key, setup_logging
from src.embedding import create_client
from src.information_extraction import extract_json

logger = logging.getLogger(__name__)

PAUSE_SECONDS = 5
SAVE_EVERY = 25


def save_results(results: list[dict], path: Path) -> None:
    path.write_text(json.dumps(results, indent=4, ensure_ascii=False), encoding="utf-8")


def extract_dataset(
    client: genai.Client, ocr_df: pd.DataFrame, output: Path, pause: float = PAUSE_SECONDS
) -> list[dict]:
    """Extract every document. Failures are logged and skipped, and progress is saved."""
    results = []
    try:
        for _, row in tqdm(ocr_df.iterrows(), total=len(ocr_df)):
            try:
                prediction = extract_json(client, row["ocr_text"])
            except Exception as error:  # noqa: BLE001 - one bad document must not stop the batch
                logger.warning("Skipped %s: %s", row["filename"], error)
            else:
                results.append({
                    "filename": row["filename"],
                    "document_type": row["document_type"],
                    "prediction": prediction,
                })
                if len(results) % SAVE_EVERY == 0:
                    save_results(results, output)
            time.sleep(pause)
    finally:
        if results:
            save_results(results, output)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract structured fields from OCR text.")
    parser.add_argument("--input", type=Path, default=OCR_RESULTS_PATH)
    parser.add_argument("--output", type=Path, default=EXTRACTION_RESULTS_PATH)
    args = parser.parse_args()
    setup_logging()

    if not args.input.is_file():
        raise SystemExit(f"OCR results not found: {args.input}. Run: python -m src.ocr_dataset")

    # An image without readable text is stored as an empty cell.
    ocr_df = pd.read_csv(args.input).dropna(subset=["ocr_text"])
    results = extract_dataset(create_client(require_api_key(), attempts=6), ocr_df, args.output)
    logger.info("Extracted %d of %d documents", len(results), len(ocr_df))


if __name__ == "__main__":
    main()
