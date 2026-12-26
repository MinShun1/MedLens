"""Overview: what the system is, how it works, and a way in."""

from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.indexing import document_type
from src.privacy import birth_year, mask_mrn
from src.ui import charts, components, state

kb = state.require_knowledge_base()
example = kb.metadata[0]

components.page_header(
    f"Ask questions about {len(kb):,} medical records",
    "MedLens finds the bills and discharge summaries that matter for a question, then answers "
    "from them with Gemini. Every answer shows which records it used and how they were found.",
    eyebrow="Clinical Document Intelligence",
)

with st.container(horizontal=True, gap="small", key="hero-actions"):
    if st.button("Ask the assistant", type="primary", icon=":material/forum:"):
        st.switch_page(state.PAGES["assistant"])
    if st.button("Browse the documents", icon=":material/folder_open:"):
        st.switch_page(state.PAGES["documents"])

# Key figures, all counted from the loaded index.
bills = sum(document_type(doc["filename"]) == "bill" for doc in kb.metadata)
diagnoses = Counter(doc["prediction"].get("diagnosis") for doc in kb.metadata if doc["prediction"].get("diagnosis"))
st.space("small")
# Two pairs of tiles: four in a row when there is room, otherwise two by two.
pairs = st.container(key="wrap-kpis").columns(2)
kpis = [*pairs[0].columns(2), *pairs[1].columns(2)]
kpis[0].metric("Records", f"{len(kb):,}", help=f"{bills:,} bills and {len(kb) - bills:,} discharge summaries", border=True)
kpis[1].metric("Patients", len(kb.patients), help="Distinct patient names, after correcting one OCR spelling", border=True)
kpis[2].metric("Diagnoses", len(diagnoses), help="Distinct diagnosis values in the extracted records", border=True)
kpis[3].metric("Dimensions", f"{kb.dimensions:,}", border=True)

# How it works: one stage at a time, each with an example from the data.
components.section("How it works", "Select a step to see what it does and an example from the data.")

STAGES = {
    "read": ":material/document_scanner: Read",
    "extract": ":material/data_object: Extract",
    "embed": ":material/scatter_plot: Embed",
    "index": ":material/database: Index",
    "retrieve": ":material/manage_search: Retrieve",
    "answer": ":material/chat: Answer",
}
stage = st.segmented_control(
    "Pipeline step",
    list(STAGES),
    format_func=STAGES.get,
    default="read",
    key="overview-stage",
    label_visibility="collapsed",
) or "read"
number = list(STAGES).index(stage) + 1


def masked_prediction(doc: dict) -> dict:
    prediction = {**doc["prediction"]}
    patient = {**(prediction.get("patient") or {})}
    patient["dob"] = birth_year(patient.get("dob")) + " (year only)"
    patient["mrn"] = mask_mrn(patient.get("mrn"))
    prediction["patient"] = patient
    return prediction


with st.container(border=True, key="wrap-stage"):
    text_col, example_col = st.columns([1, 1.25], gap="large")
    when = "Every question" if stage in ("retrieve", "answer") else "Offline, once per dataset"
    with text_col:
        st.html(f'<div class="app-step">Step {number} of 6 · {when}</div>')
    if stage == "read":
        with text_col:
            st.subheader("Read the scanned page", anchor=False)
            st.markdown(
                "Tesseract OCR converts each scanned bill or discharge summary into text. "
                "Runs of whitespace are collapsed into single spaces, and spaces before colons are removed."
            )
            st.caption("Code: `src/ocr.py`, `src/ocr_dataset.py`")
        with example_col:
            st.info(
                "The scanned images and their OCR text are not part of this repository, so there is no "
                "example for this step. The shipped data starts at the next step.",
                icon=":material/image_not_supported:",
            )
    elif stage == "extract":
        with text_col:
            st.subheader("Extract the fields", anchor=False)
            st.markdown(
                "Gemini 3.5 Flash-Lite turns the OCR text into structured JSON: hospital, patient, "
                "diagnosis, procedures, medications, insurance and charges."
            )
            st.caption("Code: `src/information_extraction.py`, `src/extraction_dataset.py`")
        with example_col:
            st.caption(f"`{example['filename']}`, as extracted. {components.MASKING_NOTE}")
            st.json(masked_prediction(example), expanded=1)
    elif stage == "embed":
        vector = kb.vectors[0]
        with text_col:
            st.subheader("Embed the text", anchor=False)
            st.markdown(
                f"Each record is written out as text and embedded with Gemini Embedding 001 into a vector "
                f"of {kb.dimensions:,} numbers. Questions are embedded the same way, so the two can be compared."
            )
            st.caption("Code: `src/indexing.py`, `src/embedding.py`, `src/build_index.py`")
        with example_col:
            values = ", ".join(f"{v:+.4f}" for v in vector[:6])
            st.caption(f"The stored vector of `{example['filename']}`")
            st.code(f"[{values}, … {kb.dimensions - 6:,} more]\nlength: {np.linalg.norm(vector):.3f}", language=None)
    elif stage == "index":
        with text_col:
            st.subheader("Store the vectors", anchor=False)
            st.markdown(
                "The vectors are kept in a FAISS flat index, which compares a question with every record. "
                "The search is exact, not approximate."
            )
            st.caption("Code: `src/indexing.py` · Files: `index/medical_index.faiss`, `index/metadata.pkl`")
        with example_col:
            st.html(
                components.facts_html(
                    [
                        ("Index type", type(kb.index).__name__),
                        ("Vectors", f"{kb.index.ntotal:,}"),
                        ("Dimensions", f"{kb.dimensions:,}"),
                        ("All vectors have length 1", "Yes" if kb.unit_length else "No"),
                    ]
                )
            )
            if kb.unit_length:
                st.caption("With unit-length vectors, ranking by distance gives the same order as ranking by cosine similarity.")
    elif stage == "retrieve":
        with text_col:
            st.subheader("Choose the records", anchor=False)
            st.markdown("Each question takes one of three routes, checked in this order.")
            st.caption("Code: `src/retrieval.py`, `src/patients.py`")
        with example_col:
            full = config.PATIENT_FULL_RECORDS[0]
            st.html(
                components.facts_html(
                    [
                        ("1 · A filename is named", "Exactly those records"),
                        ("2 · A patient's full name", f"A summary of all their records, plus the {full} most relevant in full"),
                        ("3 · Anything else", f"The {config.TOP_K} records closest in meaning"),
                    ]
                )
            )
            top = kb.patients.by_record_count()[0]
            st.caption(
                f"For example, {kb.patients.display_name(top)} has {len(kb.patients.records(top))} records. "
                f"Sending all of them would make the prompt very long, so they are summarised instead."
            )
    else:
        with text_col:
            st.subheader("Write the answer", anchor=False)
            st.markdown(
                "Gemini 3.5 Flash-Lite writes the answer. The instructions are sent separately from the "
                "records, and the records are marked as data so that text inside them is not followed as an instruction."
            )
            st.caption("Code: `src/chatbot.py`, `src/prompt.py`")
        with example_col:
            st.caption("The shape of every request")
            st.code(
                "system instruction: the assistant's rules\n\n"
                "user message:\n"
                "  Retrieved documents:\n"
                '  <patient_summary patient="…" records="…"> … </patient_summary>\n'
                '  <record filename="med_doc_bill_100001_noisy.jpg"> … </record>\n'
                "  Question: …",
                language=None,
            )

# The data
st.space("small")
chart_col, data_col = st.container(key="wrap-data").columns([1.15, 1], gap="large")
with chart_col:
    components.section("Records by diagnosis")
    counts = pd.DataFrame(diagnoses.most_common(), columns=["diagnosis", "records"])
    counts["share"] = counts["records"] / len(kb)
    st.altair_chart(charts.diagnosis_bars(counts), width="stretch")
with data_col:
    components.section("About the data")
    with st.container(border=True):
        st.markdown(
            f"**Synthetic records** from [{config.DATASET_TITLE}]({config.DATASET_URL}) by "
            f"{config.DATASET_AUTHOR}, described as programmatically generated with no real patient data. "
            "Hospital and insurer names are real organisations; the patients are generated."
        )
        st.markdown(f"Identifiers are still handled with care. {components.MASKING_NOTE}")
        st.caption(f"Licence: [{config.DATASET_LICENSE}]({config.DATASET_LICENSE_URL})")

# A way in
components.section("Try a question")
EXAMPLES = [
    ("patient", "Who is Amit Singh?"),
    ("document", "Summarize med_doc_bill_100001_noisy.jpg"),
    ("semantic", "What is Hypertension?"),
    ("semantic", "What foods are recommended for hypertension?"),
]
with st.container(key="wrap-try"):
    for column, (route, question) in zip(st.columns(len(EXAMPLES)), EXAMPLES):
        with column, st.container(border=True, height="stretch", key=f"try-card-{len(question)}"):
            components.route_badge(route)
            st.markdown(f"**{question}**")
            if st.button("Ask", key=f"try-{question}", icon=":material/arrow_forward:", type="tertiary"):
                state.ask_in_assistant(question)
