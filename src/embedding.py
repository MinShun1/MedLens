"""Gemini client creation and text embedding."""

from google import genai
from google.genai import types

from src.config import EMBEDDING_MODEL

REQUEST_TIMEOUT_MS = 60_000


def create_client(api_key: str, attempts: int = 3) -> genai.Client:
    """Create a Gemini client that retries temporary failures, such as 429 and 503."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=REQUEST_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=attempts),
        ),
    )


def embed_text(client: genai.Client, text: str) -> list[float]:
    """Return the embedding vector for one piece of text."""
    response = client.models.embed_content(model=EMBEDDING_MODEL, contents=text)
    return response.embeddings[0].values
