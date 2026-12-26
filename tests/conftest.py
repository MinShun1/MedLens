"""Shared test doubles. No test contacts the Gemini API."""

import json
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import element_tree

from src.chatbot import MedicalChatbot
from src.config import EXTRACTION_DATASET_PATH, INDEX_PATH, METADATA_PATH
from src.knowledge_base import KnowledgeBase


def _support_segmented_control_in_old_streamlit() -> None:
    """Streamlit 1.52's test runner cannot read st.segmented_control, and fails on any
    page that has one. Later versions fixed this. For older versions only, report the
    control's current selection the way the 1.52 browser client does: as option indices.
    """
    button_group = element_tree.ButtonGroup
    if "_is_single_select" in button_group.__dict__:  # the fixed implementation
        return

    def widget_state(self):
        state = element_tree.WidgetState()
        state.id = self.id
        value = getattr(self, "_value", None)  # never set by the 1.52 constructor
        if value is None:
            value = self.root.session_state[self.id]
        values = [] if value is None else value if isinstance(value, list) else [value]
        # In 1.52 the registered format function returns the option itself.
        format_func = self.root.session_state[element_tree.TESTING_KEY][self.id]
        state.int_array_value.data[:] = [self.options.index(format_func(v)) for v in values]
        return state

    button_group._widget_state = property(widget_state)


_support_segmented_control_in_old_streamlit()


class FakeGemini:
    """Stands in for genai.Client and records every call."""

    def __init__(self, vector=None, reply="Test answer"):
        self.vector = vector
        self.reply = reply
        self.error = None
        self.embedded = []
        self.prompts = []
        self.configs = []
        self.models = self

    def embed_content(self, model, contents, config=None):
        self.embedded.append(contents)
        if self.error:
            raise self.error
        return SimpleNamespace(embeddings=[SimpleNamespace(values=self.vector)])

    def generate_content(self, model, contents, config=None):
        self.prompts.append(contents)
        self.configs.append(config)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.reply)


@pytest.fixture(scope="session")
def kb():
    return KnowledgeBase.load(INDEX_PATH, METADATA_PATH)


@pytest.fixture(scope="session")
def knowledge_base(kb):
    return kb.index, kb.metadata


@pytest.fixture(scope="session")
def dataset():
    return json.loads(EXTRACTION_DATASET_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def gemini(kb):
    """A fake client whose query vector equals the first document's vector."""
    return FakeGemini(vector=kb.vectors[0].tolist())


@pytest.fixture
def bot(gemini, kb):
    return MedicalChatbot(gemini, kb)
