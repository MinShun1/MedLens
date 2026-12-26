"""Pipeline step 1: run OCR on a folder of document images.

Usage: python -m src.ocr_dataset
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
import pytesseract
from tqdm import tqdm

from src.config import DATA_DIR, OCR_RESULTS_PATH, setup_logging
from src.ocr import run_ocr

logger = logging.getLogger(__name__)


def ocr_dataset(documents: pd.DataFrame, image_folder: str | Path) -> pd.DataFrame:
    """Run OCR on every listed document. Unreadable images are logged and skipped."""
    rows = []
    for _, row in tqdm(documents.iterrows(), total=len(documents)):
        try:
            text = run_ocr(Path(image_folder) / row["filename"])
        except pytesseract.TesseractNotFoundError as error:
            raise SystemExit("Tesseract is not installed or is not on your PATH.") from error
        except (OSError, pytesseract.TesseractError) as error:
            logger.warning("Skipped %s: %s", row["filename"], error)
            continue
        rows.append({
            "filename": row["filename"],
            "document_type": row["document_type"],
            "ocr_text": text,
        })
    return pd.DataFrame(rows, columns=["filename", "document_type", "ocr_text"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OCR on a folder of document images.")
    parser.add_argument("--documents", type=Path, default=DATA_DIR / "medical_bills_ground_truth.csv",
                        help="CSV with the columns filename and document_type")
    parser.add_argument("--images", type=Path, default=DATA_DIR / "bills")
    parser.add_argument("--output", type=Path, default=OCR_RESULTS_PATH)
    args = parser.parse_args()
    setup_logging()

    if not args.documents.is_file():
        raise SystemExit(f"Document list not found: {args.documents}")

    documents = pd.read_csv(args.documents)
    results = ocr_dataset(documents, args.images)
    results.to_csv(args.output, index=False)
    logger.info("Saved %d of %d documents to %s", len(results), len(documents), args.output)


if __name__ == "__main__":
    main()
