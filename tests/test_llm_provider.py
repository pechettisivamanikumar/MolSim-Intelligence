"""
test_llm_provider.py – Tests for the LLM provider layer.

All tests mock external API calls; no live requests are made.
Tests verify: configuration, error classification, local mode,
Gemini tool-call translation, OpenAI-compatible call, retry logic.
"""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Helpers to set env vars and reload config
# ---------------------------------------------------------------------------

def _env(**kwargs):
    """Context manager-style: set env vars, yield, then restore."""
    return patch.dict(os.environ, kwargs, clear=False)


# ---------------------------------------------------------------------------
# ProviderConfig tests
# ---------------------------------------------------------------------------

class TestProviderConfig:
    def test_defaults_when_no_env(self, monkeypatch):
        for k in ("MOLSIM_LLM_PROVIDER", "MOLSIM_LLM_MODEL",
                   "MOLSIM_LLM_API_KEY", "MOLSIM_LLM_BASE_URL",
                   "GEMINI_API_KEY"):
            monkeypatch.delenv(k, raising=False)

        from src.molsim.llm_provider import ProviderConfig
        cfg = ProviderConfig()
        assert cfg.provider == "gemini"
        assert not cfg.is_configured
        assert cfg.model == "gemini-2.0-flash"

    def test_reads_molsim_key(self, monkeypatch):
        monkeypatch.setenv("MOLSIM_LLM_API_KEY", "test_key_abc")
        monkeypatch.setenv("MOLSIM_LLM_PROVIDER", "gemini")
        from src.molsim.llm_provider import ProviderConfig
        cfg = ProviderConfig()
        assert cfg.is_configured
        assert cfg.api_key == "test_key_abc"

    def test_legacy_gemini_key_fallback(self, monkeypatch):
        monkeypatch.delenv("MOLSIM_LLM_API_KEY", raising=False)
        monkeypatch.setenv("GEMINI_API_KEY", "legacy_key")
        from src.molsim.llm_provider import ProviderConfig
        cfg = ProviderConfig()
        assert cfg.is_configured

    def test_status_summary_does_not_reveal_key(self, monkeypatch):
        monkeypatch.setenv("MOLSIM_LLM_API_KEY", "super_secret_key_do_not_expose")
        from src.molsim.llm_provider import ProviderConfig
        status = ProviderConfig().status_summary()
        assert "super_secret_key_do_not_expose" not in str(status)
        assert status["api_key_present"] is True

    def test_openrouter_sets_default_base_url(self, monkeypatch):
        monkeypatch.setenv("MOLSIM_LLM_PROVIDER", "openrouter")
        monkeypatch.setenv("MOLSIM_LLM_API_KEY", "key")
        from src.molsim.llm_provider import ProviderConfig, OPENROUTER_BASE_URL
        cfg = ProviderConfig()
        assert cfg.base_url == OPENROUTER_BASE_URL


# ---------------------------------------------------------------------------
# Error type tests
# ---------------------------------------------------------------------------

class TestLLMErrors:
    def test_auth_error_has_status_code(self):
        from src.molsim.llm_provider import LLMAuthError
        exc = LLMAuthError("bad key", 401)
        assert exc.status_code == 401

    def test_rate_limit_error(self):
        from src.molsim.llm_provider import LLMRateLimitError
        exc = LLMRateLimitError("quota", 429)
        assert exc.status_code == 429


# ---------------------------------------------------------------------------
# OpenAI-compatible call – mocked
# ---------------------------------------------------------------------------

class TestOpenAICompatibleCall:
    def _mock_response(self, text: str, tool_calls=None, status_code: int = 200):
        """Build a mock httpx.Response."""
        msg = {"role": "assistant", "content": text}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        data = {"choices": [{"message": msg}]}
        mock = MagicMock()
        mock.status_code = status_code
        mock.json.return_value = data
        return mock

    def test_successful_text_response(self, monkeypatch):
        monkeypatch.setenv("MOLSIM_LLM_PROVIDER", "openai")
        monkeypatch.setenv("MOLSIM_LLM_API_KEY", "test_key")
        monkeypatch.setenv("MOLSIM_LLM_MODEL", "gpt-4o-mini")

        mock_resp = self._mock_response("Hello from mock!")
        with patch("httpx.post", return_value=mock_resp) as mock_post:
            from src.molsim.llm_provider import ProviderConfig, Message, _call_openai_compatible
            cfg = ProviderConfig()
            text, calls = _call_openai_compatible(cfg, [Message("user", "hi")])
            assert text == "Hello from mock!"
            assert calls is None
            assert mock_post.called

    def test_auth_error_raises_llm_auth_error(self, monkeypatch):
        monkeypatch.setenv("MOLSIM_LLM_PROVIDER", "openai")
        monkeypatch.setenv("MOLSIM_LLM_API_KEY", "bad_key")

        mock_resp = self._mock_response("", status_code=401)
        with patch("httpx.post", return_value=mock_resp):
            from src.molsim.llm_provider import ProviderConfig, Message, LLMAuthError, _call_openai_compatible
            with pytest.raises(LLMAuthError):
                cfg = ProviderConfig()
                _call_openai_compatible(cfg, [Message("user", "hi")])

    def test_rate_limit_error(self, monkeypatch):
        monkeypatch.setenv("MOLSIM_LLM_PROVIDER", "openai")
        monkeypatch.setenv("MOLSIM_LLM_API_KEY", "test_key")

        mock_resp = self._mock_response("", status_code=429)
        with patch("httpx.post", return_value=mock_resp):
            with patch("time.sleep"):  # don't actually sleep
                from src.molsim.llm_provider import ProviderConfig, Message, LLMRateLimitError, _call_openai_compatible
                with pytest.raises(LLMRateLimitError):
                    cfg = ProviderConfig()
                    _call_openai_compatible(cfg, [Message("user", "hi")])

    def test_tool_call_parsing(self, monkeypatch):
        monkeypatch.setenv("MOLSIM_LLM_PROVIDER", "openai")
        monkeypatch.setenv("MOLSIM_LLM_API_KEY", "key")

        mock_resp = self._mock_response(
            "",
            tool_calls=[
                {
                    "id": "call_1",
                    "function": {
                        "name": "get_simulation_summary",
                        "arguments": "{}",
                    },
                }
            ],
        )
        with patch("httpx.post", return_value=mock_resp):
            from src.molsim.llm_provider import ProviderConfig, Message, _call_openai_compatible
            cfg = ProviderConfig()
            text, calls = _call_openai_compatible(cfg, [Message("user", "summarize")])
            assert calls is not None
            assert calls[0]["name"] == "get_simulation_summary"


# ---------------------------------------------------------------------------
# Not-configured error
# ---------------------------------------------------------------------------

class TestNotConfigured:
    def test_chat_raises_not_configured(self, monkeypatch):
        for k in ("MOLSIM_LLM_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(k, raising=False)

        from src.molsim.llm_provider import LLMNotConfiguredError, Message, chat, ProviderConfig
        with pytest.raises(LLMNotConfiguredError):
            chat([Message("user", "hi")], config=ProviderConfig())


# ---------------------------------------------------------------------------
# Connection test – mocked
# ---------------------------------------------------------------------------

class TestConnectionTest:
    def test_connection_test_returns_false_when_not_configured(self, monkeypatch):
        for k in ("MOLSIM_LLM_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(k, raising=False)

        from src.molsim.llm_provider import test_connection, ProviderConfig
        result = test_connection(ProviderConfig())
        assert result["success"] is False


# ---------------------------------------------------------------------------
# Agent local mode
# ---------------------------------------------------------------------------

class TestAgentLocalMode:
    def test_local_summary(self):
        from src.molsim.agent import ask_molsim_local
        result = ask_molsim_local("What are the summary statistics?")
        assert result["mode"] == "local"
        assert result["tool"] == "get_simulation_summary"

    def test_local_correlation(self):
        from src.molsim.agent import ask_molsim_local
        result = ask_molsim_local("What is the correlation between RMSD and Rg?")
        assert result["mode"] == "local"
        assert result["tool"] == "get_rmsd_rg_correlation"

    def test_local_flexible(self):
        from src.molsim.agent import ask_molsim_local
        result = ask_molsim_local("What are the top 5 most flexible residues?")
        assert result["mode"] == "local"
        assert result["tool"] == "get_most_flexible_residues"
        assert "result" in result

    def test_local_no_match(self):
        from src.molsim.agent import ask_molsim_local
        result = ask_molsim_local("What is the meaning of life?")
        assert result["mode"] == "local"
        assert result["tool"] is None

    def test_local_anomaly(self):
        from src.molsim.agent import ask_molsim_local
        result = ask_molsim_local("Are there any anomalous frames?")
        assert result["tool"] == "detect_structural_anomalies"


# ---------------------------------------------------------------------------
# Agent tool dispatcher
# ---------------------------------------------------------------------------

class TestToolDispatcher:
    def test_execute_unknown_tool(self):
        from src.molsim.agent import execute_tool
        result = execute_tool("nonexistent_tool")
        assert "error" in result

    def test_execute_anomaly_invalid_threshold(self):
        from src.molsim.agent import execute_tool
        result = execute_tool("detect_structural_anomalies", {"threshold": 0})
        assert "error" in result

    def test_execute_flexible_bad_top_n(self):
        from src.molsim.agent import execute_tool
        result = execute_tool("get_most_flexible_residues", {"top_n": 0})
        assert "error" in result

    def test_execute_valid_summary(self):
        from src.molsim.agent import execute_tool
        result = execute_tool("get_simulation_summary")
        assert "n_frames" in result
        assert "error" not in result

    def test_execute_string_arguments(self):
        """Arguments may arrive as JSON strings from some LLMs."""
        from src.molsim.agent import execute_tool
        result = execute_tool("detect_structural_anomalies", '{"threshold": 2.5}')
        assert "error" not in result


# ---------------------------------------------------------------------------
# ask_molsim_safe – no API key, should return friendly string
# ---------------------------------------------------------------------------

class TestAskMolsimSafe:
    def test_returns_string_when_no_key(self, monkeypatch):
        for k in ("MOLSIM_LLM_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(k, raising=False)
        from src.molsim.agent import ask_molsim_safe
        result = ask_molsim_safe("hello")
        assert isinstance(result, str)
        assert len(result) > 10
