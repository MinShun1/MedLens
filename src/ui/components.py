"""Page parts used on more than one page.

Record contents come from OCR and extraction, so every value is escaped
before it is placed in HTML.
"""

from html import escape

import streamlit as st

from src import config
from src.indexing import DOCUMENT_TYPES, document_type
from src.knowledge_base import KnowledgeBase
from src.patients import name_key
from src.privacy import NOT_STATED, birth_year, mask_mrn, mask_text
from src.results import ROUTE_LABELS, RetrievedRecord
from src.ui import state

STYLESHEET = config.ROOT / "assets" / "style.css"

ROUTE_STYLE = {
    "document": ("blue", ":material/description:"),
    "patient": ("violet", ":material/person_search:"),
    "semantic": ("green", ":material/travel_explore:"),
    "not_found": ("gray", ":material/search_off:"),
}

SIMILARITY_EXPLANATION = (
    "Similarity measures how close a record's meaning is to your question, using the same "
    "embedding model for both. It is used only to rank records. It does not measure whether "
    "the answer is correct and is not a confidence score. Scores in this collection are tightly "
    "packed, so compare them with each other rather than reading any one on its own."
)

MASKING_NOTE = "Dates of birth show the year only, and medical record numbers show their last three digits."


def load_styles() -> None:
    st.html(f"<style>{STYLESHEET.read_text(encoding='utf-8')}</style>")


def page_header(title: str, lead: str, eyebrow: str | None = None) -> None:
    eyebrow_html = f'<div class="app-eyebrow">{escape(eyebrow)}</div>' if eyebrow else ""
    st.html(
        f'<header class="app-header">{eyebrow_html}<h1 class="app-title">{escape(title)}</h1>'
        f'<p class="app-lead">{escape(lead)}</p></header>'
    )


def section(title: str, note: str | None = None) -> None:
    note_html = f'<p class="app-section-note">{escape(note)}</p>' if note else ""
    st.html(f'<div class="app-section"><h2>{escape(title)}</h2>{note_html}</div>')


def route_badge(route: str) -> None:
    color, icon = ROUTE_STYLE[route]
    st.badge(ROUTE_LABELS[route], color=color, icon=icon)


def type_label(filename: str) -> str:
    return DOCUMENT_TYPES[document_type(filename)]


def similarity_text(record: RetrievedRecord) -> str:
    return "Exact match" if record.similarity is None else f"{record.similarity:.3f}"


def facts_html(rows: list[tuple[str, str]]) -> str:
    items = "".join(f"<div><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>" for k, v in rows)
    return f'<dl class="app-facts">{items}</dl>'


def list_html(values: list[str]) -> str:
    if not values:
        return '<p class="app-muted">None listed</p>'
    return '<ul class="app-list">' + "".join(f"<li>{escape(v)}</li>" for v in values) + "</ul>"


# Navigation rail


def render_rail_status() -> None:
    """Shown under the navigation on every page."""
    try:
        records = f"{len(state.knowledge_base()):,} records loaded"
        records_ok = True
    except state.IndexLoadError:
        records, records_ok = "Records not loaded", False
    has_key = bool(state.find_api_key()[0])
    key_text = "Gemini key configured" if has_key else "Gemini key not set"
    rows = "".join(
        f'<div class="app-status-row"><span class="app-dot {"is-ok" if ok else "is-warn"}"></span>{escape(text)}</div>'
        for text, ok in ((records, records_ok), (key_text, has_key))
    )
    with st.sidebar:
        st.html(f'<div class="app-status">{rows}</div>')
        if not (records_ok and has_key):
            st.page_link(state.PAGES["system"], label="How to set up", icon=":material/arrow_forward:")


def render_rail_footer() -> None:
    with st.sidebar:
        st.html(
            '<p class="app-rail-footer">MedLens is for education and research only. '
            "Not a medical device, and not medical advice.</p>"
        )


# Records


def record_facts(doc: dict, kb: KnowledgeBase) -> list[tuple[str, str]]:
    """The fields of one record, with identifiers masked."""
    prediction = doc["prediction"]
    patient = prediction.get("patient") or {}
    hospital = prediction.get("hospital") or {}
    stored_name = patient.get("name") or NOT_STATED
    name = kb.patients.display_name(name_key(stored_name)) if patient.get("name") else NOT_STATED
    rows = [
        ("Patient", name),
        ("Born", birth_year(patient.get("dob"))),
        ("Medical record no.", mask_mrn(patient.get("mrn"))),
        ("Hospital", hospital.get("name") or NOT_STATED),
        ("Hospital NPI", hospital.get("npi") or NOT_STATED),
        ("Diagnosis", prediction.get("diagnosis") or NOT_STATED),
        ("ICD-10 code", prediction.get("icd_10") or NOT_STATED),
        ("Insurance", prediction.get("insurance") or NOT_STATED),
    ]
    if name != stored_name:
        rows.insert(1, ("Name as extracted", stored_name))
    if document_type(doc["filename"]) == "bill":
        financials = prediction.get("financials") or {}
        for label, field in (
            ("Total charges", "total_charges"),
            ("Insurance adjustment", "insurance_adjustment"),
            ("Patient responsibility", "patient_responsibility"),
        ):
            value = financials.get(field)
            rows.append((label, NOT_STATED if value is None else f"{value:,.2f}"))
    return rows


def render_details(doc: dict, kb: KnowledgeBase) -> None:
    """The fields and lists of one record, with identifiers masked."""
    prediction = doc["prediction"]
    st.html(facts_html(record_facts(doc, kb)))
    procedures = [p for p in prediction.get("procedures") or [] if isinstance(p, str)]
    st.html(
        '<div class="app-lists">'
        f"<div><h4>Procedures</h4>{list_html(procedures)}</div>"
        f'<div><h4>Medications</h4>{list_html(prediction.get("medications") or [])}</div>'
        "</div>"
    )
    if prediction.get("hospital_course"):
        st.html(f'<h4 class="app-h4">Hospital course</h4><p class="app-prose">{escape(prediction["hospital_course"])}</p>')


def render_indexed_text(doc: dict) -> None:
    st.caption(
        "The text that was embedded, and that the model receives in full. In this view, "
        f"{MASKING_NOTE[0].lower()}{MASKING_NOTE[1:]}"
    )
    st.code(mask_text(doc["text"]), language=None, wrap_lines=True)


def record_title(filename: str) -> None:
    st.html(
        # <wbr> lets a long filename wrap after an underscore rather than inside a number.
        f'<div class="app-record-title"><code>{escape(filename).replace("_", "_<wbr>")}</code>'
        f'<span class="app-chip">{escape(type_label(filename))}</span></div>'
    )


def focus_document(filename: str) -> None:
    """Make Documents show this record, and clear the table's own selection."""
    st.session_state.doc_focus = filename
    st.session_state.doc_table_version = st.session_state.get("doc_table_version", 0) + 1


@st.dialog("Record", width="large")
def record_dialog(filename: str) -> None:
    kb = state.knowledge_base()
    doc = kb.metadata[kb.position_of(filename)]
    record_title(doc["filename"])
    details, text = st.tabs(["Details", "Indexed text"])
    with details:
        render_details(doc, kb)
    with text:
        render_indexed_text(doc)
    if st.button("Open in Documents", icon=":material/folder_open:"):
        focus_document(doc["filename"])
        st.switch_page(state.PAGES["documents"])


def similarity_note() -> None:
    st.info(SIMILARITY_EXPLANATION, icon=":material/info:")


def no_key_notice(action: str) -> None:
    st.warning(f"**Add a Gemini API key to {action}.**", icon=":material/key:")
    st.markdown(
        "1. Create a key in [Google AI Studio](https://aistudio.google.com/apikey).\n"
        "2. Copy `.env.example` to `.env`.\n"
        f"3. Set `{config.API_KEY_NAME}` in that file, then restart the app."
    )
