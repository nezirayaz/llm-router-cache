import os

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables from .env file
load_dotenv()

DEFAULT_LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
DEFAULT_EMBEDDING_TIMEOUT_SECONDS = float(os.getenv("EMBEDDING_TIMEOUT_SECONDS", "15"))


class LLMTimeoutError(TimeoutError):
    """Raised when an external LLM or embedding API call exceeds its timeout."""


def _to_timeout_ms(timeout_seconds: float) -> int:
    if timeout_seconds <= 0:
        raise ValueError("timeout must be a positive number of seconds")
    return max(1, int(timeout_seconds * 1000))


# Initialize the Gemini client with a default HTTP timeout
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=_to_timeout_ms(DEFAULT_LLM_TIMEOUT_SECONDS)),
)

# Map our router's decisions to actual models
MODEL_MAP = {
    "small": "gemini-3.5-flash-lite",
    "large": "gemini-2.5-flash",
}


def generate_response(
    query: str,
    model_tier: str,
    timeout: float = DEFAULT_LLM_TIMEOUT_SECONDS,
) -> str:
    """
    Sends the query to the selected model tier ('small' or 'large')
    and returns the text response.
    """
    model_name = MODEL_MAP.get(model_tier, "gemini-2.5-flash")
    config = types.GenerateContentConfig(
        http_options=types.HttpOptions(timeout=_to_timeout_ms(timeout))
    )

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=query,
            config=config,
        )
    except (httpx.TimeoutException, TimeoutError) as exc:
        raise LLMTimeoutError(
            f"LLM generation timed out after {timeout}s for model '{model_name}'"
        ) from exc

    return response.text


def get_embedding(
    text: str,
    timeout: float = DEFAULT_EMBEDDING_TIMEOUT_SECONDS,
) -> list[float]:
    """
    Converts a text string into a numerical vector (embedding).
    """
    config = types.EmbedContentConfig(
        http_options=types.HttpOptions(timeout=_to_timeout_ms(timeout))
    )

    try:
        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=text,
            config=config,
        )
    except (httpx.TimeoutException, TimeoutError) as exc:
        raise LLMTimeoutError(
            f"Embedding request timed out after {timeout}s"
        ) from exc

    return response.embeddings[0].values
