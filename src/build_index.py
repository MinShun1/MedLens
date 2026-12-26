"""Pipeline step 3: embed the extracted records and build the FAISS index.

Usage: python -m src.build_index
"""

import argparse
import json
import logging
import time
from pathlib import Path

from google import genai
from tqdm import tqdm

from src.config import EXTRACTION_DATASET_PATH, INDEX_DIR, require_api_key, setup_logging
from src.embedding import create_client, embed_text
from src.indexing import build_faiss_index, json_to_document, save_index, save_metadata

logger = logging.getLogger(__name__)

# Pause regularly to stay under the API's requests-per-minute limit.
REQUESTS_PER_PAUSE = 90
PAUSE_SECONDS = 60


def embed_documents(client: genai.Client, texts: list[str]) -> list[list[float]]:
    """Embed every text in order."""
    embeddings = []
    for i, text in enumerate(tqdm(texts)):
        if i and i % REQUESTS_PER_PAUSE == 0:
            time.sleep(PAUSE_SECONDS)
        embeddings.append(embed_text(client, text))
    return embeddings


def build(client: genai.Client, records: list[dict], output_dir: Path) -> int:
    """Build and save the index and metadata. Returns the number of documents."""
    metadata = [
        {
            "filename": record["filename"],
            "text": json_to_document(record),
            "prediction": record["prediction"],
        }
        for record in records
    ]
    index = build_faiss_index(embed_documents(client, [doc["text"] for doc in metadata]))

    # Write to temporary files first, so a failure never damages a working index.
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "medical_index.faiss"
    metadata_path = output_dir / "metadata.pkl"
    new_index = index_path.with_suffix(".new")
    new_metadata = metadata_path.with_suffix(".new")
    save_index(index, new_index)
    save_metadata(metadata, new_metadata)
    new_index.replace(index_path)
    new_metadata.replace(metadata_path)
    return len(metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the FAISS index from extracted records.")
    parser.add_argument("--input", type=Path, default=EXTRACTION_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=INDEX_DIR)
    args = parser.parse_args()
    setup_logging()

    if not args.input.is_file():
        raise SystemExit(f"Extraction results not found: {args.input}")

    records = json.loads(args.input.read_text(encoding="utf-8"))
    count = build(create_client(require_api_key(), attempts=6), records, args.output_dir)
    logger.info("Indexed %d documents in %s", count, args.output_dir)


if __name__ == "__main__":
    main()
