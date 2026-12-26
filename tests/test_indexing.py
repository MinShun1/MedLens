import os
import pickle

import pytest

from src.indexing import (
    IndexLoadError,
    build_faiss_index,
    json_to_document,
    load_knowledge_base,
    save_index,
    save_metadata,
)


def test_template_reproduces_the_shipped_index_text(dataset, knowledge_base):
    _, metadata = knowledge_base
    assert [json_to_document(item) for item in dataset] == [doc["text"] for doc in metadata]


def test_shipped_index_matches_its_metadata(dataset, knowledge_base):
    index, metadata = knowledge_base
    assert index.ntotal == len(metadata) == len(dataset) == 1000
    assert [doc["filename"] for doc in metadata] == [item["filename"] for item in dataset]


def test_document_accepts_missing_sections():
    text = json_to_document({"filename": "a.jpg", "prediction": {"hospital": None, "medications": None}})
    assert "a.jpg" in text


def test_save_and_load_round_trip(tmp_path):
    save_index(build_faiss_index([[1.0, 0.0], [0.0, 1.0]]), tmp_path / "i.faiss")
    save_metadata([{"filename": "a"}, {"filename": "b"}], tmp_path / "m.pkl")
    index, metadata = load_knowledge_base(tmp_path / "i.faiss", tmp_path / "m.pkl")
    assert index.ntotal == 2
    assert metadata[1]["filename"] == "b"


def test_size_mismatch_is_rejected(tmp_path):
    save_index(build_faiss_index([[1.0, 0.0], [0.0, 1.0]]), tmp_path / "i.faiss")
    save_metadata([{"filename": "a"}], tmp_path / "m.pkl")
    with pytest.raises(IndexLoadError, match="2 vectors"):
        load_knowledge_base(tmp_path / "i.faiss", tmp_path / "m.pkl")


def test_missing_files_are_reported(tmp_path):
    with pytest.raises(IndexLoadError, match="Missing file"):
        load_knowledge_base(tmp_path / "i.faiss", tmp_path / "m.pkl")


def test_pickle_that_would_run_code_is_rejected(tmp_path):
    class Malicious:
        def __reduce__(self):
            return os.mkdir, (str(tmp_path / "executed"),)

    save_index(build_faiss_index([[1.0, 0.0]]), tmp_path / "i.faiss")
    (tmp_path / "m.pkl").write_bytes(pickle.dumps([Malicious()]))
    with pytest.raises(IndexLoadError):
        load_knowledge_base(tmp_path / "i.faiss", tmp_path / "m.pkl")
    assert not (tmp_path / "executed").exists()


def test_empty_index_is_rejected():
    with pytest.raises(ValueError):
        build_faiss_index([])
