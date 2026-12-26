"""Answer questions about the medical records with retrieval-augmented generation."""

import logging
import time

from google import genai
from google.genai import errors, types

from src.config import GENERATION_MODEL, TOP_K
from src.embedding import create_client
from src.knowledge_base import KnowledgeBase
from src.prompt import SYSTEM_PROMPT
from src.results import Answer, Retrieval
from src.retrieval import Retriever

logger = logging.getLogger(__name__)


class AnswerError(RuntimeError):
    """An answer could not be produced. The message is safe to show to the user."""


def describe_error(error: Exception) -> str:
    """Explain an API failure in plain language."""
    code = error.code if isinstance(error, errors.APIError) else None
    if code in (400, 401, 403):
        return "Gemini rejected the request. Check that your API key is valid and active."
    if code == 429:
        return "The Gemini usage limit was reached. Wait a minute, then ask again."
    if code is not None and code >= 500:
        return "Gemini is temporarily unavailable. Try again in a moment."
    if code is None:
        return "The request to Gemini failed. Check your internet connection, then try again."
    return f"Gemini returned an unexpected error (code {code})."


def missing_note(filenames: list[str]) -> str:
    return f"Not found in the knowledge base: {', '.join(f'`{name}`' for name in filenames)}."


class MedicalChatbot:
    """Connects retrieval to answer generation."""

    def __init__(self, client: genai.Client, knowledge_base: KnowledgeBase):
        self.client = client
        self.knowledge_base = knowledge_base
        self.retriever = Retriever(client, knowledge_base)

    @classmethod
    def from_api_key(cls, api_key: str, knowledge_base: KnowledgeBase) -> "MedicalChatbot":
        return cls(create_client(api_key), knowledge_base)

    def retrieve(self, question: str, k: int = TOP_K) -> Retrieval:
        """Select the records for a question. Raises AnswerError if the API fails."""
        if not question.strip():
            raise AnswerError("Enter a question.")
        # The SDK does not wrap network errors, and their type depends on its version.
        # Every failure is therefore converted here, with the original kept in the log.
        try:
            return self.retriever.retrieve(question, k)
        except Exception as error:
            logger.exception("Retrieval failed")
            raise AnswerError(describe_error(error)) from error

    def generate(self, retrieval: Retrieval) -> str:
        """Write the answer from the selected records. Raises AnswerError on failure."""
        # Without a document, the model would have nothing to base its answer on.
        if retrieval.route == "not_found":
            return f"{missing_note(retrieval.missing_filenames)} Check the filename and try again."

        try:
            response = self.client.models.generate_content(
                model=GENERATION_MODEL,
                contents=retrieval.contents,
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
            )
        except Exception as error:
            logger.exception("Generation failed")
            raise AnswerError(describe_error(error)) from error

        if not response.text:
            logger.warning("Gemini returned no text")
            raise AnswerError("Gemini returned an empty answer. Try rephrasing your question.")
        if retrieval.missing_filenames:
            return f"{response.text}\n\n{missing_note(retrieval.missing_filenames)}"
        return response.text

    def ask(self, question: str, k: int = TOP_K) -> Answer:
        """Retrieve and generate in one call. Raises AnswerError on failure."""
        start = time.perf_counter()
        retrieval = self.retrieve(question, k)
        text = self.generate(retrieval)
        return Answer(retrieval, text, seconds=time.perf_counter() - start)
