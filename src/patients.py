"""Find the patients a question names, and summarise all of their records."""

import re
from collections import Counter, defaultdict

from src.indexing import document_type

# OCR misread some names. These spellings are matched as the same patient.
# The stored data is not changed.
NAME_ALIASES = {"sneha lyer": "sneha iyer"}
CANONICAL_NAMES = {"sneha iyer": "Sneha Iyer"}


def name_key(name: str | None) -> str:
    """Normalise a name for matching: lower case, single spaces, known OCR errors fixed."""
    key = " ".join((name or "").lower().split())
    return NAME_ALIASES.get(key, key)


def _name_pattern(spelling: str) -> str:
    """A whole-word pattern that allows any whitespace between the parts of a name."""
    parts = [re.escape(part) for part in spelling.split()]
    return r"\b" + r"\s+".join(parts) + r"\b"


def _counted(values) -> str:
    """List values with how many records contain each, most common first."""
    counts = Counter(value for value in values if value)
    if not counts:
        return "none recorded"
    return "; ".join(f"{value} ({n} {'record' if n == 1 else 'records'})" for value, n in counts.most_common())


class PatientDirectory:
    """Groups record positions by patient."""

    def __init__(self, metadata: list[dict]):
        self._metadata = metadata
        self._records: dict[str, list[int]] = defaultdict(list)
        spellings: dict[str, Counter] = defaultdict(Counter)
        for position, doc in enumerate(metadata):
            name = doc["prediction"]["patient"]["name"]
            if name:
                self._records[name_key(name)].append(position)
                spellings[name_key(name)][name] += 1

        self._names = {
            key: CANONICAL_NAMES.get(key) or counts.most_common(1)[0][0]
            for key, counts in spellings.items()
        }
        # Every spelling seen in the data, plus the canonical one, finds the patient.
        self._patterns = {
            key: re.compile(
                "|".join(_name_pattern(s) for s in sorted({*spellings[key], self._names[key]})),
                re.IGNORECASE,
            )
            for key in self._records
        }

    def __len__(self) -> int:
        return len(self._records)

    def by_record_count(self) -> list[str]:
        """Patient keys, with the most records first."""
        return sorted(self._records, key=lambda key: (-len(self._records[key]), key))

    def display_name(self, key: str) -> str:
        return self._names[key]

    def records(self, key: str) -> list[int]:
        return self._records[key]

    def find_in(self, question: str) -> list[str]:
        """Return the patients whose full name appears in the question, in order of mention."""
        found = []
        for key, pattern in self._patterns.items():
            match = pattern.search(question)
            if match:
                found.append((match.start(), key))
        return [key for _, key in sorted(found)]

    def summary(self, key: str) -> str:
        """Summarise every record of one patient. Dates of birth and record numbers are left out."""
        positions = self._records[key]
        docs = [self._metadata[i] for i in positions]
        predictions = [doc["prediction"] for doc in docs]
        is_bill = [document_type(doc["filename"]) == "bill" for doc in docs]
        bills = sum(is_bill)

        diagnoses = _counted(p.get("diagnosis") for p in predictions)
        medications = _counted(m for p in predictions for m in p.get("medications") or [])
        procedures = _counted(x for p in predictions for x in p.get("procedures") or [] if isinstance(x, str))
        hospitals = _counted((p.get("hospital") or {}).get("name") for p in predictions)
        insurance = _counted(p.get("insurance") for p in predictions)
        charged = [
            charges
            for bill, p in zip(is_bill, predictions)
            if bill and (charges := (p.get("financials") or {}).get("total_charges")) is not None
        ]
        lines = [
            f"Patient: {self._names[key]}",
            (
                f"Records: {len(docs)} ({bills} bills, {len(docs) - bills} discharge summaries). "
                "This summary covers all of them."
            ),
            f"Diagnoses: {diagnoses}",
            f"Medications: {medications}",
            f"Procedures: {procedures}",
            f"Hospitals: {hospitals}",
            f"Insurance: {insurance}",
            f"Billing: {len(charged)} of {bills} bills state total charges, adding up to {sum(charged):,.2f}.",
        ]
        return "\n".join(lines)
