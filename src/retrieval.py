"""Decide which records a question needs, and build the material for the prompt.

Three routes, checked in this order:

1. Filenames in the question: exactly those records.
2. Full patient names: a summary of all of the patient's records, plus the most
   relevant records in full, within a size limit.
3. Anything else: the k records closest in meaning (semantic search).
"""

import re

import numpy as np
from google import genai

from src.config import MAX_CONTEXT_CHARS, MAX_PATIENTS, PATIENT_FULL_RECORDS, TOP_K
from src.embedding import embed_text
from src.indexing import document_type
from src.knowledge_base import KnowledgeBase
from src.patients import name_key
from src.prompt import build_contents, wrap_patient_summary, wrap_record
from src.results import PatientCoverage, Retrieval, RetrievedRecord

FILENAME_PATTERN = re.compile(r"med_doc_\w+\.jpg", re.IGNORECASE)


class Retriever:
    def __init__(self, client: genai.Client, knowledge_base: KnowledgeBase):
        self.client = client
        self.kb = knowledge_base

    def retrieve(self, question: str, k: int = TOP_K) -> Retrieval:
        """Select the records for a question. API errors are raised unchanged."""
        filenames = list(dict.fromkeys(name.lower() for name in FILENAME_PATTERN.findall(question)))
        if filenames:
            return self._documents(question, filenames)

        patients = self.kb.patients.find_in(question)
        query = np.asarray(embed_text(self.client, question), dtype="float32")
        if patients:
            retrieval = self._patients(question, patients[:MAX_PATIENTS], query)
            retrieval.skipped_patients = [self.kb.patients.display_name(k) for k in patients[MAX_PATIENTS:]]
            return retrieval
        return self._semantic(question, query, k)

    def _record(self, position: int, method: str, rank: int, similarity: float | None, in_prompt: bool):
        doc = self.kb.metadata[position]
        prediction = doc["prediction"]
        name = (prediction.get("patient") or {}).get("name")
        return RetrievedRecord(
            filename=doc["filename"],
            document_type=document_type(doc["filename"]),
            patient=self.kb.patients.display_name(name_key(name)) if name else None,
            diagnosis=prediction.get("diagnosis"),
            method=method,
            rank=rank,
            similarity=similarity,
            in_prompt=in_prompt,
        )

    def _wrap(self, position: int) -> str:
        doc = self.kb.metadata[position]
        return wrap_record(doc["filename"], doc["text"])

    def _documents(self, question: str, filenames: list[str]) -> Retrieval:
        positions = {name: self.kb.position_of(name) for name in filenames}
        found = [p for p in positions.values() if p is not None]
        missing = [name for name, p in positions.items() if p is None]
        if not found:
            return Retrieval(question, "not_found", missing_filenames=missing, considered=len(filenames))
        return Retrieval(
            question,
            "document",
            records=[self._record(p, "exact", rank, None, True) for rank, p in enumerate(found, 1)],
            missing_filenames=missing,
            considered=len(filenames),
            contents=build_contents([self._wrap(p) for p in found], question),
        )

    def _semantic(self, question: str, query: np.ndarray, k: int) -> Retrieval:
        hits = self.kb.search(query, k)
        return Retrieval(
            question,
            "semantic",
            records=[self._record(p, "semantic", rank, score, True) for rank, (p, score) in enumerate(hits, 1)],
            considered=len(self.kb),
            candidate_scores=self.kb.similarities(query).tolist(),
            contents=build_contents([self._wrap(p) for p, _ in hits], question),
        )

    def _patients(self, question: str, keys: list[str], query: np.ndarray) -> Retrieval:
        directory = self.kb.patients
        limit = PATIENT_FULL_RECORDS[len(keys) - 1]
        ranked: dict[str, list[tuple[int, float]]] = {}
        for key in keys:
            positions = directory.records(key)
            scores = self.kb.similarities(query, positions)
            order = np.argsort(-scores, kind="stable")
            ranked[key] = [(positions[i], float(scores[i])) for i in order]

        summaries = {
            key: wrap_patient_summary(directory.display_name(key), len(ranked[key]), directory.summary(key))
            for key in keys
        }
        full = {key: limit for key in keys}

        def blocks() -> list[str]:
            out = []
            for key in keys:
                out.append(summaries[key])
                out.extend(self._wrap(p) for p, _ in ranked[key][: full[key]])
            return out

        # Keep the prompt within budget: drop the least relevant full record first,
        # from whichever patient has the most. Summaries are never dropped.
        while len(build_contents(blocks(), question)) > MAX_CONTEXT_CHARS and max(full.values()) > 1:
            key = max(keys, key=lambda name: full[name])
            full[key] -= 1

        records = [
            self._record(position, "patient", rank, score, rank <= full[key])
            for key in keys
            for rank, (position, score) in enumerate(ranked[key], 1)
        ]
        return Retrieval(
            question,
            "patient",
            records=records,
            patients=[PatientCoverage(directory.display_name(k), len(ranked[k]), full[k]) for k in keys],
            considered=sum(len(r) for r in ranked.values()),
            candidate_scores=[score for key in keys for _, score in ranked[key]],
            contents=build_contents(blocks(), question),
        )
