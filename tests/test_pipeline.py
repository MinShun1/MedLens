import json

import pandas as pd
import pytest
from PIL import Image

from src import build_index, ocr, ocr_dataset
from src.extraction_dataset import extract_dataset
from src.indexing import load_knowledge_base
from src.information_extraction import ExtractionError, parse_json_response


def test_clean_ocr_text():
    assert ocr.clean_ocr_text("  Patient :\n\n Amit   Singh ") == "Patient: Amit Singh"


@pytest.mark.parametrize("reply", ['{"a": 1}', '```json\n{"a": 1}\n```', '```\n{"a": 1}\n```'])
def test_model_json_is_parsed(reply):
    assert parse_json_response(reply) == {"a": 1}


@pytest.mark.parametrize("reply", [None, "", "Sorry, I cannot do that.", "[1, 2]"])
def test_unusable_model_json_is_rejected(reply):
    with pytest.raises(ExtractionError):
        parse_json_response(reply)


def test_one_bad_document_does_not_stop_extraction(gemini, tmp_path):
    replies = iter(['{"diagnosis": "A"}', "not json", '{"diagnosis": "C"}'])
    gemini.generate_content = lambda model, contents: type("Reply", (), {"text": next(replies)})
    ocr_df = pd.DataFrame({
        "filename": ["1.jpg", "2.jpg", "3.jpg"], "document_type": ["bill"] * 3, "ocr_text": ["x"] * 3,
    })
    output = tmp_path / "results.json"
    extract_dataset(gemini, ocr_df, output, pause=0)
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert [row["filename"] for row in saved] == ["1.jpg", "3.jpg"]


def test_unreadable_images_are_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(ocr.pytesseract, "image_to_string", lambda image: "Total : 5")
    Image.new("RGB", (4, 4)).save(tmp_path / "good.jpg")
    (tmp_path / "broken.jpg").write_text("not an image")
    documents = pd.DataFrame({
        "filename": ["good.jpg", "broken.jpg", "absent.jpg"], "document_type": ["bill"] * 3,
    })
    result = ocr_dataset.ocr_dataset(documents, tmp_path)
    assert result.to_dict("records") == [
        {"filename": "good.jpg", "document_type": "bill", "ocr_text": "Total: 5"}
    ]


def test_index_build_writes_a_loadable_index(gemini, dataset, monkeypatch, tmp_path):
    pauses = []
    monkeypatch.setattr(build_index.time, "sleep", pauses.append)
    assert build_index.build(gemini, dataset[:91], tmp_path) == 91
    index, metadata = load_knowledge_base(tmp_path / "medical_index.faiss", tmp_path / "metadata.pkl")
    assert index.ntotal == 91
    assert metadata[0].keys() == {"filename", "text", "prediction"}
    assert pauses == [build_index.PAUSE_SECONDS]


def test_failed_build_keeps_the_existing_index(gemini, dataset, tmp_path):
    build_index.build(gemini, dataset[:3], tmp_path)
    before = (tmp_path / "medical_index.faiss").read_bytes()
    gemini.error = ConnectionError("offline")
    with pytest.raises(ConnectionError):
        build_index.build(gemini, dataset[:5], tmp_path)
    assert (tmp_path / "medical_index.faiss").read_bytes() == before
