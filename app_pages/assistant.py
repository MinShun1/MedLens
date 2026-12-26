"""Assistant: ask questions, and see the records behind each answer."""

import time
from html import escape

import streamlit as st

from src.chatbot import AnswerError
from src.results import ROUTE_LABELS, Answer
from src.ui import components, state

AVATARS = {"user": ":material/person:", "assistant": ":material/clinical_notes:"}

EXAMPLES = [
    "Who is Amit Singh?",
    "Summarize med_doc_bill_100001_noisy.jpg",
    "List medications for Amit Singh",
    "What is Hypertension?",
    "What foods are recommended for hypertension?",
]

WAYS_TO_ASK = [
    (
        "About a patient",
        (
            "Use the patient's full name, such as Amit Singh. The answer draws on a summary of all of "
            "that patient's records, plus the most relevant records in full."
        ),
    ),
    (
        "About one document",
        (
            "Include its full filename, such as med_doc_bill_100001_noisy.jpg. "
            "The assistant then reads exactly that record."
        ),
    ),
    (
        "About a condition",
        (
            "Ask a general health question. Answers from general medical knowledge "
            "should be labelled as such, and are not personal medical advice."
        ),
    ),
]

kb = state.require_knowledge_base()
bot = state.bot()
messages = st.session_state.messages
answers = st.session_state.answers

# The conversation column is narrower than the other pages, for easier reading.
st.html("<style>.stMainBlockContainer, [data-testid='stBottomBlockContainer'] { max-width: 54rem; }</style>")


def clear_conversation() -> None:
    st.session_state.messages = []
    st.session_state.answers = {}
    st.session_state.pop("inspect_answer", None)


def render_rail() -> None:
    with st.sidebar:
        st.button(
            "New conversation",
            icon=":material/add_comment:",
            width="stretch",
            disabled=not messages,
            on_click=clear_conversation,
        )
        st.html('<div class="app-rail-heading">Try asking</div>')
        for example in EXAMPLES:
            st.button(
                example,
                key=f"rail-{example}",
                type="tertiary",
                disabled=bot is None,
                on_click=state.queue_question,
                args=(example,),
            )


def render_evidence(answer: Answer, answer_id: int) -> None:
    """The source line, the records used, and a link to the full retrieval view."""
    retrieval = answer.retrieval
    if answer.error:
        coverage = "These records were selected, but no answer was written."
    else:
        coverage = f"{retrieval.coverage_text()} · {answer.seconds:.1f} s"
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"source-{answer_id}"):
        components.route_badge(retrieval.route)
        st.html(f'<span class="app-source">{escape(coverage)}</span>')

    used = retrieval.in_prompt
    if not used:
        return
    with st.expander(f"Evidence · {len(used)} {'record' if len(used) == 1 else 'records'} sent to the model", expanded=True):
        for record in used:
            with st.container(horizontal=True, vertical_alignment="center", key=f"ev-{answer_id}-{record.filename}"):
                patient = record.patient or "Patient not stated"
                st.html(
                    f'<div class="app-ev"><code>{escape(record.filename)}</code>'
                    f'<span>{escape(patient)} · {escape(record.diagnosis or "Diagnosis not stated")}</span></div>'
                )
                st.html(
                    f'<div class="app-ev-score"><span>{escape(components.similarity_text(record))}</span>'
                    f'<small>{"rank " + str(record.rank) if record.similarity is not None else "by filename"}</small></div>'
                )
                if st.button("View", key=f"view-{answer_id}-{record.filename}", type="tertiary", icon=":material/open_in_new:"):
                    components.record_dialog(record.filename)
        summary_only = len(retrieval.records) - len(used)
        if summary_only:
            st.caption(f"{summary_only} more records are covered by the patient summary only.")
        if retrieval.route != "document":
            st.caption("Similarity ranks records by closeness in meaning to the question. It is not a confidence score.")
        if st.button("Inspect retrieval", key=f"inspect-{answer_id}", icon=":material/query_stats:"):
            state.inspect(answer_id)


def render_message(message: dict, position: int) -> None:
    role = message["role"]
    # The container key gives each role its own CSS class.
    with st.container(key=f"{role}-message-{position}"), st.chat_message(role, avatar=AVATARS[role]):
        if message.get("error"):
            st.warning(message["content"], icon=":material/error:")
        else:
            st.markdown(message["content"])
        if message.get("answer_id") in answers:
            render_evidence(answers[message["answer_id"]], message["answer_id"])


def answer_question(question: str) -> dict:
    """Retrieve, then generate, showing each real stage as it happens."""
    start = time.perf_counter()
    retrieval = None
    with st.status("Finding the relevant records…", expanded=False) as status:
        try:
            retrieval = bot.retrieve(question)
            status.write(f"{ROUTE_LABELS[retrieval.route]}: {retrieval.coverage_text()}")
            if retrieval.route != "not_found":
                status.update(label="Writing the answer…")
            text = bot.generate(retrieval)
            status.update(label=f"Answered in {time.perf_counter() - start:.1f} s", state="complete")
            error = False
        except AnswerError as failure:
            status.update(label="The question could not be answered", state="error")
            text, error = str(failure), True

    message = {"role": "assistant", "content": text, "error": error}
    if retrieval is not None:
        message["answer_id"] = state.store_answer(Answer(retrieval, text, error, time.perf_counter() - start))
    return message


components.page_header(
    "Assistant",
    "Ask MedLens about a patient, a document or a condition. Each answer lists the records it used.",
)

question = st.chat_input("Ask about the medical records", disabled=bot is None)
pending = st.session_state.pop("pending_question", None)
if pending and bot is not None:
    question = pending

if bot is None:
    components.no_key_notice("ask questions")
    if pending:
        st.caption(f"Your question was not sent: {pending}")

if question:
    messages.append({"role": "user", "content": question})

# Drawn after the question is stored, so the rail always matches the conversation.
render_rail()

if not messages:
    st.html(
        '<dl class="app-ways">'
        + "".join(f"<div><dt>{escape(t)}</dt><dd>{escape(d)}</dd></div>" for t, d in WAYS_TO_ASK)
        + "</dl>"
    )
    if bot is not None:
        components.section("Start with an example")
        with st.container(horizontal=True, gap="small", key="examples"):
            for example in EXAMPLES:
                st.button(example, key=f"start-{example}", on_click=state.queue_question, args=(example,))

for position, message in enumerate(messages):
    render_message(message, position)

if question:
    position = len(messages)
    with st.container(key=f"assistant-message-{position}"), st.chat_message("assistant", avatar=AVATARS["assistant"]):
        reply = answer_question(question)
        if reply["error"]:
            st.warning(reply["content"], icon=":material/error:")
        else:
            st.markdown(reply["content"])
        if reply.get("answer_id"):
            render_evidence(answers[reply["answer_id"]], reply["answer_id"])
    messages.append(reply)
