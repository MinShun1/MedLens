import re
from collections import Counter

import numpy as np
import pytest

from src.privacy import birth_year, mask_mrn, mask_text

AMIT = "amit singh"


def test_directory_has_ten_patients_with_corrected_names(kb):
    names = [kb.patients.display_name(key) for key in kb.patients.by_record_count()]
    assert len(names) == 10
    assert "Sneha Iyer" in names and "Sneha lyer" not in names
    assert sum(len(kb.patients.records(key)) for key in kb.patients.by_record_count()) == 997


def test_summary_counts_match_a_direct_count(kb):
    assert "Records: 107 (49 bills, 58 discharge summaries)" in kb.patients.summary(AMIT)
    for key in kb.patients.by_record_count():
        positions = kb.patients.records(key)
        predictions = [kb.metadata[i]["prediction"] for i in positions]
        bills = sum("_bill_" in kb.metadata[i]["filename"] for i in positions)
        summary = kb.patients.summary(key)

        assert f"Records: {len(positions)} ({bills} bills, {len(positions) - bills} discharge summaries)" in summary
        for diagnosis, n in Counter(p["diagnosis"] for p in predictions).items():
            assert f"{diagnosis} ({n} {'record' if n == 1 else 'records'})" in summary
        for medication, n in Counter(m for p in predictions for m in p["medications"]).items():
            assert f"{medication} ({n} {'record' if n == 1 else 'records'})" in summary


def test_summary_leaves_out_identifiers(kb):
    summary = kb.patients.summary(AMIT)
    assert "1978" not in summary
    assert "1039485" not in summary


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Compare Neha Gupta with Amit Singh", ["neha gupta", "amit singh"]),
        ("What did AMIT SINGH's discharge say?", ["amit singh"]),
        ("Amit Singhal is not a patient", []),
        ("Who is Amit?", []),
    ],
)
def test_names_are_found_in_order_of_mention(kb, question, expected):
    assert kb.patients.find_in(question) == expected


def test_knowledge_base_scores(kb):
    assert kb.unit_length
    distances, indices = kb.index.search(kb.vectors[:1], 5)
    scores = kb.similarities(kb.vectors[0], indices[0].tolist())
    assert np.allclose(scores, 1 - distances[0] / 2, atol=1e-5)


def test_neighbours_exclude_the_record_itself(kb):
    neighbours = kb.neighbours(0, k=5)
    assert len(neighbours) == 5
    assert 0 not in [position for position, _ in neighbours]
    scores = [score for _, score in neighbours]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize(("value", "expected"), [("1978-11-03", "1978"), (None, "Not stated"), ("", "Not stated")])
def test_birth_year(value, expected):
    assert birth_year(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [("MRN-1039485", "•••485"), ("1039485", "•••485"), (None, "Not stated"), ("None", "Not stated")],
)
def test_mask_mrn(value, expected):
    assert mask_mrn(value) == expected


def test_masked_text_contains_no_full_identifiers(kb):
    for doc in kb.metadata:
        masked = mask_text(doc["text"])
        patient = doc["prediction"]["patient"]
        if patient["dob"]:
            assert patient["dob"] not in masked
        if patient["mrn"]:
            assert re.sub(r"\D", "", patient["mrn"]) not in masked
        assert doc["filename"] in masked
