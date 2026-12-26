"""System: status, architecture, settings, data provenance and limitations."""

import platform
from importlib import metadata

import streamlit as st

from src import config
from src.embedding import REQUEST_TIMEOUT_MS
from src.ui import components, state

PACKAGES = ["streamlit", "google-genai", "faiss-cpu", "numpy", "pandas", "altair"]

# White steps with navy outlines and text, for the pale panel in assets/style.css.
NODE = 'shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="#1B3350", penwidth=1.5, fontcolor="#1B3350"'
API = 'fillcolor="#9AD3CB"'
GRAPH_STYLE = (
    'rankdir=TB; bgcolor="transparent"; nodesep=0.3; ranksep=0.32; '
    'node [fontname="Helvetica", fontsize=12, margin="0.18,0.09", ' + NODE + "]; "
    'edge [color="#4F647A", penwidth=1.5, fontcolor="#1B3350", fontname="Helvetica", fontsize=11, arrowsize=0.7];'
)

ANSWER_GRAPH = f"""
digraph {{
  {GRAPH_STYLE}
  question [label="Question"];
  lookup [label="Look up the named records"];
  embed [label="Embed the question\\nGemini Embedding 001", {API}];
  patient [label="Summarise each patient,\\nrank their records"];
  search [label="Search all records,\\nkeep the top {config.TOP_K}"];
  prompt [label="Build the prompt,\\nrecords marked as data"];
  model [label="Write the answer\\nGemini 3.5 Flash-Lite", {API}];
  answer [label="Answer and evidence"];
  question -> lookup [label=" filename"];
  question -> embed [label=" anything else"];
  embed -> patient [label=" patient name"];
  embed -> search [label=" other"];
  lookup -> prompt; patient -> prompt; search -> prompt;
  prompt -> model -> answer;
}}
"""

BUILD_GRAPH = f"""
digraph {{
  {GRAPH_STYLE}
  images [label="Scanned bills and discharge summaries"];
  ocr [label="Read the text\\nTesseract OCR"];
  extract [label="Extract the fields\\nGemini 3.5 Flash-Lite", {API}];
  text [label="Write each record as text"];
  embed [label="Embed each record\\nGemini Embedding 001", {API}];
  store [label="FAISS index + metadata", shape=cylinder, style=filled];
  images -> ocr -> extract -> text -> embed -> store;
}}
"""


def version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def card(title: str, value: str, badge: tuple[str, str, str] | None, rows: list[tuple[str, str]]) -> None:
    with st.container(border=True, height="stretch"):
        st.html(f'<div class="app-card-label">{title}</div><div class="app-card-value">{value}</div>')
        if badge:
            st.badge(badge[0], color=badge[1], icon=badge[2])
        st.html(components.facts_html(rows))


components.page_header(
    "System",
    "How MedLens is set up: what is loaded, how a question flows through it, and what to keep in mind.",
)

api_key, key_source = state.find_api_key()
try:
    kb = state.knowledge_base()
except state.IndexLoadError as error:
    kb, index_error = None, str(error)

cards = st.container(key="wrap-cards").columns(4)
with cards[0]:
    if kb:
        card(
            "Knowledge base",
            f"{len(kb):,} records",
            ("Loaded", "green", ":material/check_circle:"),
            [("Index", type(kb.index).__name__), ("Dimensions", f"{kb.dimensions:,}"), ("Patients", str(len(kb.patients)))],
        )
    else:
        card("Knowledge base", "Not loaded", ("Error", "red", ":material/error:"), [("Reason", index_error)])
with cards[1]:
    card(
        "Gemini API key",
        "Configured" if api_key else "Not set",
        ("Ready", "green", ":material/key:") if api_key else ("Needed to ask", "orange", ":material/key_off:"),
        [("Found in", key_source or "Nowhere yet"), ("Checked", "On the first request")],
    )
with cards[2]:
    card(
        "Models",
        "Gemini",
        None,
        [("Embeddings", config.EMBEDDING_MODEL), ("Answers", config.GENERATION_MODEL), ("Extraction", config.GENERATION_MODEL)],
    )
with cards[3]:
    card("Runtime", f"Python {platform.python_version()}", None, [(name, version(name)) for name in PACKAGES[:4]])

if not api_key:
    components.no_key_notice("use the assistant")

components.section("Architecture")
view = st.segmented_control(
    "Diagram",
    ["answer", "build"],
    format_func={"answer": "Answering a question", "build": "Building the index"}.get,
    default="answer",
    key="system-diagram",
    label_visibility="collapsed",
) or "answer"
with st.container(border=True, key="diagram"):
    st.graphviz_chart(ANSWER_GRAPH if view == "answer" else BUILD_GRAPH)
    if view == "answer":
        st.caption(
            "Teal steps call the Gemini API. Every route reads the records from the FAISS index and its metadata."
        )
    else:
        st.caption(
            "Run once, offline. The shipped index was built this way. The scanned images are not included. "
            "Teal steps call the Gemini API."
        )

settings_col, privacy_col = st.container(key="wrap-two").columns(2, gap="large")
with settings_col:
    components.section("Settings", "Set in src/config.py and src/embedding.py.")
    full = " / ".join(str(n) for n in config.PATIENT_FULL_RECORDS)
    st.html(
        components.facts_html(
            [
                ("Records from semantic search", str(config.TOP_K)),
                ("Patients per question", f"Up to {config.MAX_PATIENTS}"),
                ("Full records per patient", f"{full} for 1 / 2 / 3 patients"),
                ("Prompt size limit", f"{config.MAX_CONTEXT_CHARS:,} characters"),
                ("Request timeout", f"{REQUEST_TIMEOUT_MS // 1000} s"),
                ("Attempts per request", "3, retrying rate limits and server errors"),
            ]
        )
    )
with privacy_col:
    components.section("Data and privacy")
    st.markdown(
        f"- **Source:** [{config.DATASET_TITLE}]({config.DATASET_URL}) by {config.DATASET_AUTHOR}, "
        f"licensed [{config.DATASET_LICENSE}]({config.DATASET_LICENSE_URL}).\n"
        "- **Synthetic:** the dataset describes every record as programmatically generated, with no real "
        "patient data. Hospital and insurer names are real organisations.\n"
        f"- **On screen:** {components.MASKING_NOTE.lower()}\n"
        "- **Sent to Gemini:** the question and the selected records, including identifiers. The model is told "
        "not to repeat dates of birth or record numbers unless asked.\n"
        "- **Logs:** the app's own log messages do not include questions or record text.\n"
        "- **Conversations:** kept only for the current browser session."
    )

components.section("Limitations")
st.markdown(
    "- Answer quality has not been measured against a labelled test set.\n"
    "- The extracted data contains OCR and extraction errors. For example, 86 of the 176 Essential "
    "Hypertension records give the ICD-10 code as “110” instead of “I10”, and one hospital appears under "
    "five spellings. One misread patient name (“Sneha lyer”) is matched to “Sneha Iyer”.\n"
    "- A patient is recognised only by their full name. A first name alone uses semantic search.\n"
    "- Patient summaries count values as they were extracted. They are not clinically checked.\n"
    "- Similarity scores between records are tightly packed: across all pairs, 98% fall between 0.77 and 0.94.\n"
    "- MedLens is for education and research. It is not a medical device and does not give medical advice."
)
