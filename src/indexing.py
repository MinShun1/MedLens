"""Build, save and load the FAISS index and its metadata."""

import pickle
from pathlib import Path

import faiss
import numpy as np


class IndexLoadError(RuntimeError):
    """The index or its metadata is missing, damaged or inconsistent."""


DOCUMENT_TYPES = {"bill": "Bill", "discharge_summary": "Discharge summary"}


def document_type(filename: str) -> str:
    """Return "bill" or "discharge_summary", read from the filename."""
    return "discharge_summary" if "discharge_summary" in filename.lower() else "bill"


def json_to_document(item: dict) -> str:
    """Turn one extracted record into the text that is embedded and shown to the model.

    This template reproduces the text stored in index/metadata.pkl exactly.
    Changing it means the index must be rebuilt.
    """
    prediction = item["prediction"]
    hospital = prediction.get("hospital") or {}
    patient = prediction.get("patient") or {}
    financials = prediction.get("financials") or {}

    procedures = "\n".join(
        f"- {p if isinstance(p, str) else p.get('desc', '')}"
        for p in prediction.get("procedures") or []
    )
    medications = "\n".join(f"- {m}" for m in prediction.get("medications") or [])

    return f"""
Filename:
{item['filename']}

Hospital
Name: {hospital.get('name')}
Address: {hospital.get('address')}
NPI: {hospital.get('npi')}

Patient
Name: {patient.get('name')}
DOB: {patient.get('dob')}
MRN: {patient.get('mrn')}

Diagnosis:
{prediction.get('diagnosis')}

ICD-10:
{prediction.get('icd_10')}

Hospital Course:
{prediction.get('hospital_course')}

Procedures:
{procedures}

Medications:
{medications}

Insurance:
{prediction.get('insurance')}

Financials
Total Charges:
{financials.get('total_charges')}

Insurance Adjustment:
{financials.get('insurance_adjustment')}

Patient Responsibility:
{financials.get('patient_responsibility')}
""".strip()


def build_faiss_index(embeddings: list[list[float]]) -> faiss.Index:
    """Create an exact L2 index from a list of equal-length vectors."""
    if not embeddings:
        raise ValueError("Cannot build an index without embeddings.")
    vectors = np.array(embeddings, dtype="float32")
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return index


def save_index(index: faiss.Index, path: str | Path) -> None:
    faiss.write_index(index, str(path))


def save_metadata(metadata: list[dict], path: str | Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(metadata, f)


class _PlainDataUnpickler(pickle.Unpickler):
    """Load lists, dicts, strings and numbers only.

    A normal pickle can run code while loading. The metadata never needs that,
    so any file that asks to import something is rejected.
    """

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Unexpected object in metadata: {module}.{name}")


def load_knowledge_base(
    index_path: str | Path, metadata_path: str | Path
) -> tuple[faiss.Index, list[dict]]:
    """Load the index and metadata, and check that they belong together."""
    for path in (index_path, metadata_path):
        if not Path(path).is_file():
            raise IndexLoadError(f"Missing file: {path}. Run: python -m src.build_index")

    try:
        index = faiss.read_index(str(index_path))
        with open(metadata_path, "rb") as f:
            metadata = _PlainDataUnpickler(f).load()
    except (RuntimeError, EOFError, pickle.UnpicklingError) as error:
        raise IndexLoadError(f"The index could not be read: {error}") from error

    # Records are matched to vectors by position, so the counts must be equal.
    if index.ntotal != len(metadata):
        raise IndexLoadError(
            f"The index has {index.ntotal} vectors but the metadata has {len(metadata)} records. "
            "Rebuild both with: python -m src.build_index"
        )
    return index, metadata
