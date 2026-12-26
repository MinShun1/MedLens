"""Read text from document images with Tesseract."""

import re
from pathlib import Path

import pytesseract
from PIL import Image


def clean_ocr_text(text: str) -> str:
    """Collapse whitespace and remove the space before colons."""
    text = re.sub(r"\s+", " ", text)
    return text.replace(" :", ":").strip()


def run_ocr(image_path: str | Path) -> str:
    """Return the cleaned text of one image."""
    with Image.open(image_path) as image:
        text = pytesseract.image_to_string(image)
    return clean_ocr_text(text)
