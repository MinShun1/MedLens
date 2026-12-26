"""Documents: browse, filter and open every indexed record."""

from html import escape

import pandas as pd
import streamlit as st

from src import config
from src.indexing import DOCUMENT_TYPES, document_type
from src.patients import name_key
from src.ui import components, state

kb = state.require_knowledge_base()
session = st.session_state
session.setdefault("doc_focus", None)
session.setdefault("doc_table_version", 0)

ALL_TYPES = "All"
TYPE_OPTIONS = {ALL_TYPES: "All", "bill": "Bills", "discharge_summary": "Discharge summaries"}
ALL_PATIENTS = "All patients"
ALL_HOSPITALS = "All hospitals"
FILTER_KEYS = ("doc-search", "doc-type", "doc-diagnosis", "doc-patient", "doc-hospital")


@st.cache_data(show_spinner=False)
def build_table(index_path: str) -> pd.DataFrame:
    rows = []
    for doc in kb.metadata:
        p = doc["prediction"]
        stored = (p.get("patient") or {}).get("name")
        kind = document_type(doc["filename"])
        charges = (p.get("financials") or {}).get("total_charges") if kind == "bill" else None
        patient = kb.patients.display_name(name_key(stored)) if stored else None
        searchable = [
            doc["filename"],
            patient,  # the corrected name shown in the table, such as "Sneha Iyer"
            stored,  # the name as extracted, such as "Sneha lyer"
            p.get("diagnosis"),
            p.get("icd_10"),
            (p.get("hospital") or {}).get("name"),
            p.get("insurance"),
            *(p.get("medications") or []),
            *(x for x in p.get("procedures") or [] if isinstance(x, str)),
        ]
        rows.append(
            {
                "filename": doc["filename"],
                "kind": kind,
                "type": DOCUMENT_TYPES[kind],
                "patient": patient,
                "diagnosis": p.get("diagnosis"),
                "hospital": (p.get("hospital") or {}).get("name"),
                "charges": charges,
                "search": " ".join(str(v) for v in searchable if v).lower(),
            }
        )
    return pd.DataFrame(rows)


def clear_filters() -> None:
    for key in FILTER_KEYS:
        session.pop(key, None)


table = build_table(str(config.INDEX_PATH))

components.page_header(
    "Documents",
    f"Browse all {len(kb):,} extracted records. Select one to see its fields, the text that was indexed, "
    "and the records most similar to it.",
)

with st.container(border=True, key="doc-filters"):
    top = st.container(key="wrap-doc-search").columns([2.2, 1.5], vertical_alignment="bottom")
    search = top[0].text_input(
        "Search",
        placeholder="Filename, patient, diagnosis, medication, procedure…",
        icon=":material/search:",
        key="doc-search",
    )
    kind = top[1].segmented_control(
        "Type", list(TYPE_OPTIONS), format_func=TYPE_OPTIONS.get, default=ALL_TYPES, key="doc-type"
    ) or ALL_TYPES
    bottom = st.container(key="wrap-doc-selects").columns(3)
    diagnoses = bottom[0].multiselect(
        "Diagnosis", sorted(table.diagnosis.dropna().unique()), placeholder="All diagnoses", key="doc-diagnosis"
    )
    patient = bottom[1].selectbox(
        "Patient", [ALL_PATIENTS, *[kb.patients.display_name(k) for k in kb.patients.by_record_count()]], key="doc-patient"
    )
    hospital = bottom[2].selectbox(
        "Hospital", [ALL_HOSPITALS, *table.hospital.value_counts().index], key="doc-hospital"
    )

view = table
for term in search.lower().split():
    view = view[view.search.str.contains(term, regex=False)]
if kind != ALL_TYPES:
    view = view[view.kind == kind]
if diagnoses:
    view = view[view.diagnosis.isin(diagnoses)]
if patient != ALL_PATIENTS:
    view = view[view.patient == patient]
if hospital != ALL_HOSPITALS:
    view = view[view.hospital == hospital]

filtered = len(view) != len(table)
with st.container(horizontal=True, vertical_alignment="center", key="doc-count"):
    st.html(f'<span class="app-count"><strong>{len(view):,}</strong> of {len(table):,} records</span>')
    st.button("Clear filters", icon=":material/filter_alt_off:", type="tertiary", disabled=not filtered, on_click=clear_filters)


def text_or(value, fallback: str) -> str:
    """A table cell as text. pandas 3 stores a missing string as NaN, which is not falsy."""
    return value if isinstance(value, str) and value else fallback


def render_similar(position: int) -> None:
    st.caption(
        "Similarity between this record's stored vector and each other record's. "
        "It shows closeness in meaning and is used only for ranking."
    )
    for other, score in kb.neighbours(position, k=5):
        doc = kb.metadata[other]
        row = table.iloc[other]
        with st.container(horizontal=True, vertical_alignment="center", key=f"similar-{doc['filename']}"):
            st.html(
                f'<div class="app-ev"><code>{escape(doc["filename"])}</code>'
                f'<span>{escape(text_or(row.patient, "Patient not stated"))} · '
                f'{escape(text_or(row.diagnosis, "Diagnosis not stated"))}</span></div>'
            )
            st.html(f'<div class="app-ev-score"><span>{score:.3f}</span></div>')
            st.button(
                "Open",
                key=f"open-{doc['filename']}",
                type="tertiary",
                icon=":material/arrow_forward:",
                on_click=components.focus_document,
                args=(doc["filename"],),
            )


def render_detail(filename: str | None) -> None:
    with st.container(border=True, key="doc-detail"):
        position = kb.position_of(filename) if filename else None
        if position is None:
            st.html(
                '<div class="app-empty"><span class="material-symbols-rounded">touch_app</span>'
                "<h3>Select a record</h3><p>Choose a row in the table to see its fields, the text that "
                "was indexed, and the most similar records.</p></div>"
            )
            return
        doc = kb.metadata[position]
        components.record_title(doc["filename"])
        details, text, similar = st.tabs(["Details", "Indexed text", "Similar records"])
        with details:
            components.render_details(doc, kb)
        with text:
            components.render_indexed_text(doc)
        with similar:
            render_similar(position)
        if st.button("Ask about this document", type="primary", icon=":material/forum:", width="stretch"):
            state.ask_in_assistant(f"Summarize {doc['filename']}")


if view.empty:
    with st.container(border=True, key="doc-none"):
        st.html(
            '<div class="app-empty"><span class="material-symbols-rounded">search_off</span>'
            "<h3>No records match these filters</h3><p>Try a shorter search, or clear the filters.</p></div>"
        )
else:
    table_col, detail_col = st.container(key="wrap-doc-layout").columns([1.6, 1], gap="large")
    with table_col:
        filters = (search, kind, tuple(diagnoses), patient, hospital)
        # The filename already names the document type, so the table leaves that column out.
        event = st.dataframe(
            view[["filename", "patient", "diagnosis", "hospital", "charges"]],
            key=f"doc-table-{session.doc_table_version}-{abs(hash(filters))}",
            on_select="rerun",
            selection_mode="single-row",
            hide_index=True,
            height=min(600, 38 + 35 * len(view)),
            width="stretch",
            column_config={
                "filename": st.column_config.TextColumn("Filename", width=320),
                "patient": st.column_config.TextColumn("Patient", width=110),
                "diagnosis": st.column_config.TextColumn("Diagnosis", width="medium"),
                "hospital": st.column_config.TextColumn("Hospital", width="medium"),
                "charges": st.column_config.NumberColumn(
                    "Total charges", format="%.2f", help="Bills only. The currency is not stated in the records."
                ),
            },
        )
        if event.selection.rows:
            session.doc_focus = view.iloc[event.selection.rows[0]]["filename"]
    with detail_col:
        render_detail(session.doc_focus)

st.caption("Only the extracted records are included here. The scanned document images are not part of this repository.")
