"""Loaded resources, the API key and what is shared between pages."""

import streamlit as st

from src import config
from src.chatbot import MedicalChatbot
from src.indexing import IndexLoadError
from src.knowledge_base import KnowledgeBase
from src.results import Answer

PAGES = {
    "overview": "app_pages/overview.py",
    "assistant": "app_pages/assistant.py",
    "documents": "app_pages/documents.py",
    "retrieval": "app_pages/retrieval.py",
    "system": "app_pages/system.py",
}


def init() -> None:
    state = st.session_state
    state.setdefault("messages", [])  # chat messages, in order
    state.setdefault("answers", {})  # answer id -> Answer, for the evidence and insights views


def find_api_key() -> tuple[str, str]:
    """Return the key and where it was found. Streamlit secrets come first."""
    try:
        key = st.secrets.get(config.API_KEY_NAME, "")
    except FileNotFoundError:  # no secrets.toml
        key = ""
    if key:
        return key.strip(), "Streamlit secrets"
    key = config.get_api_key()
    return key, "environment or .env file" if key else ""


@st.cache_resource(show_spinner="Loading the medical records...")
def _load_knowledge_base(index_path: str, metadata_path: str) -> KnowledgeBase:
    return KnowledgeBase.load(index_path, metadata_path)


def knowledge_base() -> KnowledgeBase:
    """The indexed records. Raises IndexLoadError if they cannot be loaded."""
    return _load_knowledge_base(str(config.INDEX_PATH), str(config.METADATA_PATH))


def require_knowledge_base() -> KnowledgeBase:
    """The indexed records, or an explanation that stops the page."""
    try:
        return knowledge_base()
    except IndexLoadError as error:
        st.error("**The medical records could not be loaded.**", icon=":material/database_off:")
        st.markdown(str(error))
        st.stop()


@st.cache_resource(show_spinner=False)
def _load_bot(api_key: str, index_path: str, metadata_path: str) -> MedicalChatbot:
    return MedicalChatbot.from_api_key(api_key, _load_knowledge_base(index_path, metadata_path))


def bot() -> MedicalChatbot | None:
    """The assistant, or None when no API key is set."""
    api_key, _ = find_api_key()
    if not api_key:
        return None
    return _load_bot(api_key, str(config.INDEX_PATH), str(config.METADATA_PATH))


def store_answer(answer: Answer) -> int:
    answer_id = len(st.session_state.answers) + 1
    st.session_state.answers[answer_id] = answer
    return answer_id


def ask_in_assistant(question: str) -> None:
    """Open the assistant and ask this question there."""
    st.session_state.pending_question = question
    st.switch_page(PAGES["assistant"])


def queue_question(question: str) -> None:
    """Button callback on the assistant page: ask on the next run."""
    st.session_state.pending_question = question


def inspect(answer_id: int) -> None:
    """Open Retrieval insights with this answer selected."""
    st.session_state.inspect_answer = answer_id
    st.switch_page(PAGES["retrieval"])
