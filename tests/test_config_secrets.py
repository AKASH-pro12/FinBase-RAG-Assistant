"""Unit tests for dynamic Settings env loading and Streamlit Secrets precedence."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from src.config import get_settings


def test_settings_reads_updated_env_values_at_instantiation_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "  placeholder_unit_test_key_alpha  ")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("GROQ_TEMPERATURE", "0.25")
    monkeypatch.setenv("GROQ_MAX_TOKENS", "1024")
    monkeypatch.setenv("EMBEDDING_MODEL", "custom/test-embed-model")

    s1 = get_settings()
    assert s1.groq_api_key == "placeholder_unit_test_key_alpha"
    assert s1.groq_model == "openai/gpt-oss-120b"
    assert s1.groq_temperature == 0.25
    assert s1.groq_max_tokens == 1024
    assert s1.embedding_model == "custom/test-embed-model"

    # Mutate environment AFTER src.config was already imported — fresh get_settings() must reflect updates
    monkeypatch.setenv("GROQ_API_KEY", "placeholder_unit_test_key_beta")
    monkeypatch.setenv("GROQ_MAX_TOKENS", "1536")
    monkeypatch.setenv("GROQ_TEMPERATURE", "0.0")
    s2 = get_settings()
    assert s2.groq_api_key == "placeholder_unit_test_key_beta"
    assert s2.groq_max_tokens == 1536
    assert s2.groq_temperature == 0.0


def test_streamlit_secrets_override_stale_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    import app

    monkeypatch.setenv("GROQ_API_KEY", "stale_env_placeholder")
    monkeypatch.setenv("GROQ_MAX_TOKENS", "768")
    fake_secrets = {
        "GROQ_API_KEY": "  fresh_secret_placeholder  ",
        "GROQ_MAX_TOKENS": "1536",
    }
    with patch.object(app.st, "secrets", fake_secrets):
        app._sync_streamlit_secrets_to_env()

    s = get_settings()
    assert os.environ["GROQ_API_KEY"] == "fresh_secret_placeholder"
    assert s.groq_api_key == "fresh_secret_placeholder"
    assert s.groq_max_tokens == 1536


def test_local_env_preserved_when_secrets_missing_or_blank(monkeypatch: pytest.MonkeyPatch) -> None:
    import app

    monkeypatch.setenv("GROQ_API_KEY", "local_env_placeholder")
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    # Empty secrets must NOT wipe or override existing local env values
    with patch.object(app.st, "secrets", {"GROQ_API_KEY": "   "}):
        app._sync_streamlit_secrets_to_env()
    assert get_settings().groq_api_key == "local_env_placeholder"

    # Raising/unavailable st.secrets must be handled safely without crashing
    class _BrokenSecrets:
        def __contains__(self, item: object) -> bool:
            raise RuntimeError("secrets file missing")

    with patch.object(app.st, "secrets", _BrokenSecrets()):
        app._sync_streamlit_secrets_to_env()
    assert get_settings().groq_api_key == "local_env_placeholder"
    assert get_settings().embedding_model == "BAAI/bge-small-en-v1.5"
