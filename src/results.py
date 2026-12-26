"""What retrieval found and what the model answered, kept for the interface."""

from dataclasses import dataclass, field
from typing import Literal

Route = Literal["document", "patient", "semantic", "not_found"]
Method = Literal["exact", "patient", "semantic"]

ROUTE_LABELS = {
    "document": "Exact document",
    "patient": "Patient records",
    "semantic": "Semantic search",
    "not_found": "Not found",
}


@dataclass(frozen=True)
class RetrievedRecord:
    filename: str
    document_type: str  # "bill" or "discharge_summary"
    patient: str | None
    diagnosis: str | None
    method: Method
    rank: int  # 1 = closest, within its own ranking
    similarity: float | None  # cosine similarity; None for an exact filename match
    in_prompt: bool  # False when the record is only covered by a patient summary


@dataclass(frozen=True)
class PatientCoverage:
    name: str
    total_records: int
    full_records: int


@dataclass
class Retrieval:
    question: str
    route: Route
    records: list[RetrievedRecord] = field(default_factory=list)
    patients: list[PatientCoverage] = field(default_factory=list)
    missing_filenames: list[str] = field(default_factory=list)
    skipped_patients: list[str] = field(default_factory=list)  # named, but over the patient limit
    considered: int = 0  # records that were scored or looked up
    candidate_scores: list[float] = field(default_factory=list)  # every score computed, for charts
    contents: str = ""  # exactly what is sent to the model as the user message

    @property
    def in_prompt(self) -> list[RetrievedRecord]:
        return [record for record in self.records if record.in_prompt]

    def coverage_text(self) -> str:
        """One line that says what the answer is based on."""
        if self.route == "patient":
            parts = [
                f"a summary of all {p.total_records} records for {p.name}, "
                f"with the {p.full_records} most relevant in full"
                for p in self.patients
            ]
            text = "Based on " + "; and ".join(parts) + "."
            if self.skipped_patients:
                text += (
                    f" Only {len(self.patients)} patients are used per question, "
                    f"so {', '.join(self.skipped_patients)} {'was' if len(self.skipped_patients) == 1 else 'were'} left out."
                )
            return text
        if self.route == "document":
            n = len(self.in_prompt)
            return f"Based on {n} {'document' if n == 1 else 'documents'} named in the question."
        if self.route == "semantic":
            return f"Based on the {len(self.in_prompt)} records closest in meaning to the question."
        return "No matching document was found, so the model was not asked."


@dataclass
class Answer:
    retrieval: Retrieval
    text: str
    error: bool = False
    seconds: float = 0.0
