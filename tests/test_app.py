"""Run every page without a browser. No test contacts the Gemini API."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import chatbot, config
from src.config import ROOT
from src.ui.state import PAGES

PATIENT_QUESTION = "Who is Amit Singh?"
FIRST_RECORD = "med_doc_bill_100001_noisy.jpg"
# Identifiers of the first record, which must never appear in full on screen.
FULL_DOB, FULL_MRN = "1978-11-03", "1039485"


@pytest.fixture
def run_app(gemini, monkeypatch):
    st.cache_resource.clear()
    st.cache_data.clear()
    monkeypatch.setattr(chatbot, "create_client", lambda api_key: gemini)
    # A developer's own .env file must not influence the tests.
    monkeypatch.setattr(config, "load_dotenv", lambda path: None)

    def run(api_key="test", page=None, **state):
        monkeypatch.setenv(config.API_KEY_NAME, api_key)
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        for key, value in state.items():
            app.session_state[key] = value
        app.run()
        if page:
            app.switch_page(PAGES[page]).run()
        return app

    yield run
    st.cache_resource.clear()
    st.cache_data.clear()


def rendered(app: AppTest) -> str:
    """Everything the page sent to the browser, as text."""
    parts = []

    def walk(node):
        if getattr(node, "proto", None) is not None:
            parts.append(str(node.proto))
        for child in getattr(node, "children", {}).values():
            walk(child)

    walk(app._tree)
    return "\n".join(parts)


def button(container, label):
    return next(b for b in container.button if b.label == label)


def ask(app: AppTest, question: str) -> AppTest:
    return app.chat_input[0].set_value(question).run()


def texts(message) -> list[str]:
    """The markdown in a chat message. A live answer also contains its status lines."""
    return [m.value for m in message.markdown]


@pytest.mark.parametrize("api_key", ["test", ""])
@pytest.mark.parametrize("page", list(PAGES))
def test_every_page_renders(run_app, page, api_key):
    app = run_app(api_key=api_key, page=page)
    assert not app.exception
    text = rendered(app)
    assert FULL_DOB not in text and FULL_MRN not in text
    status = "Gemini key configured" if api_key else "Gemini key not set"
    assert status in text


def test_missing_key_explains_setup_and_disables_questions(run_app):
    app = run_app(api_key="", page="assistant")
    assert "API key" in app.warning[0].value
    assert app.chat_input[0].disabled


def test_conversation_shows_evidence_and_can_be_cleared(run_app):
    app = run_app(page="assistant")
    assert button(app.sidebar, "New conversation").disabled

    ask(app, PATIENT_QUESTION)
    assert not app.exception
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert "Test answer" in texts(app.chat_message[1])
    assert app.expander[0].label == "Evidence · 10 records sent to the model"
    assert "107 records for Amit Singh" in rendered(app)
    assert not button(app.sidebar, "New conversation").disabled

    button(app.sidebar, "New conversation").click().run()
    assert len(app.chat_message) == 0


def test_example_in_the_rail_asks_it(run_app, gemini):
    app = run_app(page="assistant")
    button(app.sidebar, PATIENT_QUESTION).click().run()
    assert texts(app.chat_message[0]) == [PATIENT_QUESTION]
    assert len(gemini.prompts) == 1


def test_api_failure_is_shown_and_the_chat_continues(run_app, gemini):
    app = run_app(page="assistant")
    gemini.error = ConnectionError("offline")
    ask(app, PATIENT_QUESTION)
    assert not app.exception
    assert "internet connection" in app.chat_message[1].warning[0].value

    gemini.error = None
    ask(app, PATIENT_QUESTION)
    assert "Test answer" in texts(app.chat_message[3])


def test_overview_question_opens_the_assistant(run_app, gemini):
    app = run_app()
    button(app, "Ask").click().run()  # the first card: "Who is Amit Singh?"
    assert not app.exception
    assert texts(app.chat_message[0]) == [PATIENT_QUESTION]
    assert len(gemini.prompts) == 1


def test_inspect_retrieval_opens_the_answer(run_app):
    app = run_app(page="assistant")
    ask(app, "What is hypertension?")
    button(app, "Inspect retrieval").click().run()
    assert not app.exception
    assert app.selectbox[0].value == 1
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Records checked"] == "1,000"
    assert metrics["Sent in full"] == "7"
    text = rendered(app)
    assert "not a confidence score" in text
    assert FULL_DOB not in text and FULL_MRN not in text


def test_retrieval_test_query_runs_without_generating(run_app, gemini):
    app = run_app(page="retrieval", **{"insight-mode": "test"})
    app.text_input[0].input("Compare Amit Singh and Neha Gupta")
    button(app, "Retrieve").click().run()
    assert not app.exception
    assert gemini.prompts == [] and len(gemini.embedded) == 1
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Records checked"] == "197"
    assert metrics["Sent in full"] == "12"


def test_retrieval_without_questions_offers_the_assistant(run_app):
    app = run_app(page="retrieval")
    assert "No questions yet" in rendered(app)


def test_document_detail_masks_identifiers(run_app):
    app = run_app(page="documents", doc_focus=FIRST_RECORD)
    text = rendered(app)
    assert FIRST_RECORD in text
    assert "1978" in text and "485" in text
    assert FULL_DOB not in text and FULL_MRN not in text


def test_similar_record_without_a_patient_name(run_app):
    # One of this record's five most similar records has no patient name.
    # pandas 3 stores the missing name as NaN, which once crashed the page.
    app = run_app(page="documents", doc_focus="med_doc_discharge_summary_200360_noisy.jpg")
    assert not app.exception
    assert "Patient not stated" in rendered(app)


def test_document_filters_and_empty_state(run_app):
    app = run_app(page="documents")
    app.text_input[0].input("metformin").run()
    assert "of 1,000 records" in rendered(app)
    assert not button(app, "Clear filters").disabled

    app.text_input[0].input("no such words anywhere").run()
    assert "No records match these filters" in rendered(app)

    button(app, "Clear filters").click().run()
    assert "<strong>1,000</strong> of 1,000 records" in rendered(app)


def test_search_finds_a_patient_by_the_corrected_name(run_app):
    app = run_app(page="documents")
    app.text_input[0].input("sneha iyer").run()  # 88 of these records were extracted as "Sneha lyer"
    assert "<strong>98</strong> of 1,000 records" in rendered(app)


def test_ask_about_a_document_hands_over(run_app, gemini):
    app = run_app(page="documents", doc_focus=FIRST_RECORD)
    button(app, "Ask about this document").click().run()
    assert not app.exception
    assert texts(app.chat_message[0]) == [f"Summarize {FIRST_RECORD}"]
    assert gemini.embedded == []  # filenames are looked up, not embedded


@pytest.mark.parametrize("page", list(PAGES))
def test_unloadable_index_is_explained(run_app, monkeypatch, tmp_path, page):
    monkeypatch.setattr(config, "INDEX_PATH", tmp_path / "missing.faiss")
    app = run_app(page=page)
    assert not app.exception
    text = rendered(app)
    assert "could not be loaded" in text or "Not loaded" in text
