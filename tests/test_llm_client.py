import httpx
import pytest

import llm_client
from llm_client import LLMTimeoutError, generate_response, get_embedding


def test_llm_client_passes_timeout_and_raises_on_timeout(monkeypatch):
    captured_timeouts = {}

    def fake_generate_content(model, contents, config):
        captured_timeouts["generate_ms"] = config.http_options.timeout
        raise httpx.ReadTimeout("generation timed out")

    def fake_embed_content(model, contents, config):
        captured_timeouts["embed_ms"] = config.http_options.timeout
        raise httpx.ReadTimeout("embedding timed out")

    monkeypatch.setattr(llm_client.client.models, "generate_content", fake_generate_content)
    monkeypatch.setattr(llm_client.client.models, "embed_content", fake_embed_content)

    with pytest.raises(LLMTimeoutError, match="timed out"):
        generate_response("Hello", "small", timeout=12.5)

    with pytest.raises(LLMTimeoutError, match="timed out"):
        get_embedding("Hello", timeout=7.0)

    assert captured_timeouts["generate_ms"] == 12500
    assert captured_timeouts["embed_ms"] == 7000
