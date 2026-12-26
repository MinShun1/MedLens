"""Retrieval insights: what was retrieved for a question, how it was scored, and what the model received."""

from html import escape

import pandas as pd
import streamlit as st

from src.chatbot import AnswerError
from src.config import MAX_CONTEXT_CHARS
from src.privacy import mask_text
from src.prompt import SYSTEM_PROMPT
from src.results import Retrieval
from src.ui import charts, components, state

kb = state.require_knowledge_base()
session = st.session_state
answers = session.answers

CONVERSATION = "conversation"
TEST = "test"
MODES = {CONVERSATION: ":material/forum: From this conversation", TEST: ":material/science: Test a query"}

# Arriving from "Inspect retrieval" on the assistant page.
inspect_id = session.pop("inspect_answer", None)
if inspect_id in answers:
    session["insight-mode"] = CONVERSATION
    session["insight-answer"] = inspect_id

components.page_header(
    "Retrieval insights",
    "See which records were chosen for a question, how they were scored, and exactly what the model received.",
)

session.setdefault("insight-mode", CONVERSATION)
mode = st.segmented_control(
    "Source", list(MODES), format_func=MODES.get, key="insight-mode", label_visibility="collapsed"
) or CONVERSATION


def pick_from_conversation() -> Retrieval | None:
    if not answers:
        with st.container(border=True, key="insight-none"):
            st.html(
                '<div class="app-empty"><span class="material-symbols-rounded">forum</span>'
                "<h3>No questions yet</h3><p>Ask the assistant a question, then come back here to see how its "
                "records were chosen. You can also test a query without asking the model.</p></div>"
            )
            if st.button("Go to the assistant", icon=":material/forum:", type="primary"):
                st.switch_page(state.PAGES["assistant"])
        return None
    ids = list(reversed(answers))
    if session.get("insight-answer") not in ids:
        session["insight-answer"] = ids[0]
    answer_id = st.selectbox(
        "Question",
        ids,
        format_func=lambda i: answers[i].retrieval.question,
        key="insight-answer",
    )
    return answers[answer_id].retrieval


def run_test(question: str) -> None:
    bot = state.bot()
    try:
        session.test_retrieval = bot.retrieve(question)
        session.test_error = None
    except AnswerError as error:
        session.test_retrieval, session.test_error = None, str(error)


def pick_from_test() -> Retrieval | None:
    st.caption(
        "Runs retrieval only: the question is embedded (one API call, or none for a filename), "
        "and no answer is generated."
    )
    has_key = bool(state.find_api_key()[0])
    with st.form("test-query", border=False):
        columns = st.columns([4, 1], vertical_alignment="bottom")
        question = columns[0].text_input(
            "Question", placeholder="For example: Which records mention knee osteoarthritis?", disabled=not has_key
        )
        submitted = columns[1].form_submit_button("Retrieve", type="primary", width="stretch", disabled=not has_key)
    if not has_key:
        components.no_key_notice("test a query")
        return None
    if submitted and question.strip():
        with st.spinner("Retrieving…"):
            run_test(question.strip())
    if session.get("test_error"):
        st.warning(session.test_error, icon=":material/error:")
    return session.get("test_retrieval")


retrieval = pick_from_conversation() if mode == CONVERSATION else pick_from_test()
if retrieval is None:
    st.stop()

scored = [r for r in retrieval.records if r.similarity is not None]
with st.container(horizontal=True, vertical_alignment="center", gap="small", key="insight-route"):
    components.route_badge(retrieval.route)
    st.html(f'<span class="app-source">{escape(retrieval.coverage_text())}</span>')

tiles = st.container(key="wrap-tiles").columns(3)
tiles[0].metric(
    "Records checked", f"{retrieval.considered:,}", border=True, help="Records scored, or looked up by filename"
)
tiles[1].metric("Sent in full", len(retrieval.in_prompt), border=True)
tiles[2].metric(
    "Prompt characters",
    f"{len(retrieval.contents):,}",
    border=True,
    help=f"Length of the user message, without the system instruction. The limit is {MAX_CONTEXT_CHARS:,}.",
)

if retrieval.route == "not_found":
    st.info("No record has that filename, so nothing was sent to the model.", icon=":material/search_off:")
    st.stop()

if scored:
    components.section(
        "How similar each candidate was",
        "Every record that was scored, grouped by similarity. Lines mark the records sent to the model in full; "
        "hover for details.",
    )
    st.html(
        '<div class="app-legend">'
        f'<span><i class="app-swatch is-line"></i>Sent in full ({len(retrieval.in_prompt)})</span>'
        f'<span><i class="app-swatch is-bar"></i>All candidates ({len(retrieval.candidate_scores):,})</span>'
        "</div>"
    )
    st.altair_chart(charts.similarity_histogram(retrieval.candidate_scores, retrieval.in_prompt), width="stretch")
    components.similarity_note()
else:
    st.info(
        "These records were found by their filenames, so no similarity was calculated.",
        icon=":material/description:",
    )

components.section("Ranked records")
rows = pd.DataFrame(
    [
        {
            "rank": r.rank,
            "similarity": r.similarity,
            "filename": r.filename,
            "patient": r.patient,
            "diagnosis": r.diagnosis,
            "sent": "Full record" if r.in_prompt else "Summary only",
        }
        for r in retrieval.records
    ]
)
st.dataframe(
    rows,
    hide_index=True,
    width="stretch",
    height=min(420, 38 + 35 * len(rows)),
    column_config={
        "rank": st.column_config.NumberColumn("Rank", width="small"),
        "filename": st.column_config.TextColumn("Filename", width=320),
        "patient": st.column_config.TextColumn("Patient"),
        "diagnosis": st.column_config.TextColumn("Diagnosis", width="medium"),
        "similarity": st.column_config.NumberColumn(
            "Similarity", format="%.3f", help="Cosine similarity to the question. Not a confidence score."
        ),
        "sent": st.column_config.TextColumn("Sent to the model"),
    },
)
if retrieval.route == "patient":
    st.caption("Records marked “Summary only” are not sent in full. They are covered by the patient summary.")

with st.expander("What the model received", icon=":material/data_object:"):
    st.caption(
        f"{components.MASKING_NOTE} The model received the full record text, with an instruction "
        "not to repeat these identifiers unless asked. Similarity scores are never sent."
    )
    message, instruction = st.tabs(["User message", "System instruction"])
    with message:
        st.code(mask_text(retrieval.contents), language=None, wrap_lines=True, height=420)
    with instruction:
        st.code(SYSTEM_PROMPT.strip(), language=None, wrap_lines=True, height=420)
