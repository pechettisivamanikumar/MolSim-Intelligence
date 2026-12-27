"""
llm_provider.py – Provider-independent LLM integration layer.

Supports:
  - Google Gemini (via google-genai SDK)
  - OpenAI-compatible APIs (OpenAI, OpenRouter, local vLLM, etc.)
    via httpx and standard chat-completions endpoint

Configuration (environment variables):
  MOLSIM_LLM_PROVIDER   = gemini | openai | openrouter | <custom>
  MOLSIM_LLM_MODEL      = e.g. gemini-2.0-flash, gpt-4o-mini, etc.
  MOLSIM_LLM_API_KEY    = your API key
  MOLSIM_LLM_BASE_URL   = optional custom base URL (OpenAI-compatible)

  Legacy support:
  GEMINI_API_KEY         = read if MOLSIM_LLM_API_KEY is not set

Rules:
  - Never print or log the API key.
  - Never fall back silently to another provider.
  - Return clear, structured errors to the caller.
  - Do not retry infinitely; enforce bounded retries with backoff.
  - When no key is configured, local mode is used automatically.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_PROVIDER_ENV = "MOLSIM_LLM_PROVIDER"
_MODEL_ENV = "MOLSIM_LLM_MODEL"
_KEY_ENV = "MOLSIM_LLM_API_KEY"
_BASE_URL_ENV = "MOLSIM_LLM_BASE_URL"
_LEGACY_KEY_ENV = "GEMINI_API_KEY"

DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"

MAX_RETRIES = 3
TIMEOUT_SECONDS = 60.0
BACKOFF_BASE = 2.0  # seconds


class ProviderConfig:
    """Resolved provider configuration from environment variables."""

    def __init__(self) -> None:
        self.provider: str = (
            os.getenv(_PROVIDER_ENV, "gemini").lower().strip()
        )
        self.api_key: Optional[str] = (
            os.getenv(_KEY_ENV) or os.getenv(_LEGACY_KEY_ENV)
        )
        self.base_url: Optional[str] = os.getenv(_BASE_URL_ENV)
        self.model: Optional[str] = os.getenv(_MODEL_ENV)

        # Resolve defaults
        if not self.model:
            self.model = (
                DEFAULT_GEMINI_MODEL
                if self.provider == "gemini"
                else DEFAULT_OPENAI_MODEL
            )

        # Resolve base URL defaults
        if not self.base_url:
            if self.provider == "openrouter":
                self.base_url = OPENROUTER_BASE_URL
            elif self.provider in ("openai",):
                self.base_url = OPENAI_BASE_URL

    @property
    def is_configured(self) -> bool:
        """True if a provider and key are present."""
        return bool(self.api_key)

    def status_summary(self) -> Dict[str, Any]:
        """Return status information without revealing the API key."""
        return {
            "provider": self.provider,
            "model": self.model,
            "api_key_present": bool(self.api_key),
            "api_key_prefix": (
                self.api_key[:6] + "…"
                if self.api_key and len(self.api_key) > 6
                else "—"
            ),
            "base_url": self.base_url,
            "is_configured": self.is_configured,
        }


# ---------------------------------------------------------------------------
# Error types
# ---------------------------------------------------------------------------

class LLMProviderError(Exception):
    """Base error from the LLM provider layer."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMAuthError(LLMProviderError):
    """Invalid or missing API key (HTTP 401/403)."""


class LLMRateLimitError(LLMProviderError):
    """API quota exceeded (HTTP 429)."""


class LLMServiceError(LLMProviderError):
    """Provider returned a 5xx or unexpected error."""


class LLMNotConfiguredError(LLMProviderError):
    """No provider configured; must use local mode."""


# ---------------------------------------------------------------------------
# Message type
# ---------------------------------------------------------------------------

class Message:
    """A single chat message."""

    def __init__(self, role: str, content: str) -> None:
        self.role = role  # "user" | "assistant" | "system"
        self.content = content

    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


# ---------------------------------------------------------------------------
# Retry helper
# ---------------------------------------------------------------------------

def _with_retries(fn, max_retries: int = MAX_RETRIES):
    """
    Call *fn()* up to *max_retries* times with exponential backoff on rate
    limit errors.  Reraises any non-retryable error immediately.
    """
    for attempt in range(max_retries):
        try:
            return fn()
        except LLMRateLimitError as exc:
            if attempt == max_retries - 1:
                raise
            wait = BACKOFF_BASE ** attempt
            logger.warning(
                "Rate limit hit (attempt %d/%d). Retrying in %.1fs…",
                attempt + 1,
                max_retries,
                wait,
            )
            time.sleep(wait)
        except LLMAuthError:
            raise  # never retry auth errors
        except LLMServiceError as exc:
            if attempt == max_retries - 1:
                raise
            wait = BACKOFF_BASE ** attempt
            logger.warning(
                "Service error '%s' (attempt %d/%d). Retrying in %.1fs…",
                exc,
                attempt + 1,
                max_retries,
                wait,
            )
            time.sleep(wait)


# ---------------------------------------------------------------------------
# Gemini provider
# ---------------------------------------------------------------------------

def _call_gemini(
    config: ProviderConfig,
    messages: List[Message],
    tools: Optional[List[Dict]] = None,
    system_instruction: Optional[str] = None,
) -> Tuple[str, Optional[List[Dict]]]:
    """
    Call Google Gemini via the google-genai SDK.

    Returns
    -------
    (text_response, tool_calls)
        text_response is the model's text output (may be empty string).
        tool_calls is a list of {name, arguments} dicts, or None.
    """
    try:
        from google import genai
        from google.genai import types as genai_types
    except ImportError as exc:
        raise LLMProviderError(
            f"google-genai is not installed: {exc}. "
            "Install with: pip install google-genai"
        ) from exc

    client = genai.Client(
        api_key=config.api_key,
        http_options={"timeout": int(TIMEOUT_SECONDS * 1000)},
    )

    # Convert messages to Gemini Content format
    contents = []
    for msg in messages:
        role = "user" if msg.role == "user" else "model"
        contents.append(
            genai_types.Content(
                role=role,
                parts=[genai_types.Part(text=msg.content)],
            )
        )

    # Build tools
    gemini_tools = None
    if tools:
        func_decls = []
        for t in tools:
            params = t.get("parameters") or {}
            # Convert to Gemini Schema
            fd = genai_types.FunctionDeclaration(
                name=t["name"],
                description=t.get("description", ""),
                parameters=genai_types.Schema(
                    type=genai_types.Type.OBJECT,
                    properties={
                        k: _json_schema_to_genai(v)
                        for k, v in params.get("properties", {}).items()
                    },
                    required=params.get("required", []),
                ) if params.get("properties") else None,
            )
            func_decls.append(fd)
        gemini_tools = [genai_types.Tool(function_declarations=func_decls)]

    gen_config = genai_types.GenerateContentConfig(
        system_instruction=system_instruction,
    ) if system_instruction else None

    def _do_call():
        try:
            response = client.models.generate_content(
                model=config.model,
                contents=contents,
                tools=gemini_tools,
                config=gen_config,
            )
        except Exception as exc:
            _classify_exception(exc)
            raise

        # Parse tool calls
        tool_calls_out: Optional[List[Dict]] = None
        for candidate in response.candidates or []:
            for part in (candidate.content.parts or []):
                if part.function_call:
                    tool_calls_out = tool_calls_out or []
                    # Convert proto args to dict
                    args = dict(part.function_call.args or {})
                    tool_calls_out.append({
                        "name": part.function_call.name,
                        "arguments": args,
                    })

        text = response.text or ""
        return text, tool_calls_out

    return _with_retries(_do_call)


def _json_schema_to_genai(schema: Dict) -> "genai_types.Schema":
    """Convert a JSON Schema property dict to a Gemini Schema object."""
    from google.genai import types as gt
    type_map = {
        "string": gt.Type.STRING,
        "number": gt.Type.NUMBER,
        "integer": gt.Type.INTEGER,
        "boolean": gt.Type.BOOLEAN,
        "array": gt.Type.ARRAY,
        "object": gt.Type.OBJECT,
    }
    t = type_map.get(schema.get("type", "string"), gt.Type.STRING)
    return gt.Schema(
        type=t,
        description=schema.get("description"),
    )


# ---------------------------------------------------------------------------
# OpenAI-compatible provider (handles OpenAI, OpenRouter, local APIs)
# ---------------------------------------------------------------------------

def _call_openai_compatible(
    config: ProviderConfig,
    messages: List[Message],
    tools: Optional[List[Dict]] = None,
    system_instruction: Optional[str] = None,
) -> Tuple[str, Optional[List[Dict]]]:
    """
    Call an OpenAI-compatible chat completions API via httpx.

    Returns
    -------
    (text_response, tool_calls)
    """
    import httpx

    base_url = config.base_url or OPENAI_BASE_URL
    url = base_url.rstrip("/") + "/chat/completions"

    msgs = []
    if system_instruction:
        msgs.append({"role": "system", "content": system_instruction})
    msgs.extend([m.to_dict() for m in messages])

    payload: Dict[str, Any] = {
        "model": config.model,
        "messages": msgs,
    }
    if tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                },
            }
            for t in tools
        ]
        payload["tool_choice"] = "auto"

    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }
    if config.provider == "openrouter":
        headers["HTTP-Referer"] = "https://molsim-intelligence"
        headers["X-Title"] = "MolSim Intelligence"

    def _do_call():
        try:
            response = httpx.post(
                url,
                json=payload,
                headers=headers,
                timeout=TIMEOUT_SECONDS,
            )
        except httpx.TimeoutException as exc:
            raise LLMServiceError(f"Request timed out after {TIMEOUT_SECONDS}s") from exc
        except httpx.NetworkError as exc:
            raise LLMServiceError(f"Network error: {exc}") from exc

        if response.status_code == 401:
            raise LLMAuthError("Invalid or missing API key (HTTP 401).", 401)
        if response.status_code == 403:
            raise LLMAuthError("Access forbidden (HTTP 403).", 403)
        if response.status_code == 429:
            raise LLMRateLimitError("API rate limit exceeded (HTTP 429).", 429)
        if response.status_code >= 500:
            raise LLMServiceError(
                f"Provider returned HTTP {response.status_code}.", response.status_code
            )

        try:
            data = response.json()
        except Exception as exc:
            raise LLMServiceError(f"Malformed JSON response: {exc}") from exc

        if "error" in data:
            raise LLMServiceError(
                f"Provider error: {data['error'].get('message', data['error'])}"
            )

        choice = data.get("choices", [{}])[0]
        msg = choice.get("message", {})
        text = msg.get("content") or ""

        tool_calls_out: Optional[List[Dict]] = None
        if msg.get("tool_calls"):
            tool_calls_out = []
            for tc in msg["tool_calls"]:
                args_raw = tc["function"].get("arguments", "{}")
                try:
                    args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                except json.JSONDecodeError:
                    args = {}
                tool_calls_out.append({
                    "name": tc["function"]["name"],
                    "arguments": args,
                    "id": tc.get("id"),
                })
        return text, tool_calls_out

    return _with_retries(_do_call)


# ---------------------------------------------------------------------------
# Exception classifier
# ---------------------------------------------------------------------------

def _classify_exception(exc: Exception) -> None:
    """Convert provider SDK exceptions to our error types, then reraise."""
    msg = str(exc).lower()
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)

    if code in (401, 403) or "invalid api key" in msg or "unauthorized" in msg:
        raise LLMAuthError(str(exc), code) from exc
    if code == 429 or "quota" in msg or "rate limit" in msg:
        raise LLMRateLimitError(str(exc), code) from exc
    if (code or 0) >= 500 or "server error" in msg:
        raise LLMServiceError(str(exc), code) from exc


# ---------------------------------------------------------------------------
# Public unified call interface
# ---------------------------------------------------------------------------

def chat(
    messages: List[Message],
    tools: Optional[List[Dict]] = None,
    system_instruction: Optional[str] = None,
    config: Optional[ProviderConfig] = None,
) -> Tuple[str, Optional[List[Dict]]]:
    """
    Send a chat request to the configured LLM provider.

    Parameters
    ----------
    messages:
        Conversation history as :class:`Message` objects.
    tools:
        Optional tool schemas in OpenAI function-calling format.
        The provider layer translates them for each provider.
    system_instruction:
        System prompt text.
    config:
        :class:`ProviderConfig`.  If None, reads from environment.

    Returns
    -------
    (text_response, tool_calls)
        text_response: model's text output.
        tool_calls: list of {name, arguments} or None.

    Raises
    ------
    LLMNotConfiguredError
        If no API key is available.
    LLMAuthError, LLMRateLimitError, LLMServiceError
        On API errors.
    """
    if config is None:
        config = ProviderConfig()

    if not config.is_configured:
        raise LLMNotConfiguredError(
            "No API key configured. Set MOLSIM_LLM_API_KEY (or GEMINI_API_KEY) "
            "in your .env file, or use local mode."
        )

    provider = config.provider
    logger.debug("Calling provider=%s model=%s", provider, config.model)

    if provider == "gemini":
        return _call_gemini(config, messages, tools, system_instruction)
    elif provider in ("openai", "openrouter"):
        return _call_openai_compatible(config, messages, tools, system_instruction)
    elif provider == "local":
        raise LLMNotConfiguredError("Provider is set to 'local'. Use local analysis tools.")
    else:
        # Try OpenAI-compatible for any other provider (e.g., Ollama, vLLM)
        if config.base_url:
            logger.info(
                "Unknown provider '%s'; attempting OpenAI-compatible call to %s",
                provider,
                config.base_url,
            )
            return _call_openai_compatible(config, messages, tools, system_instruction)
        raise LLMProviderError(
            f"Unknown provider '{provider}' and no MOLSIM_LLM_BASE_URL set."
        )


# ---------------------------------------------------------------------------
# Connection test
# ---------------------------------------------------------------------------

def test_connection(config: Optional[ProviderConfig] = None) -> Dict[str, Any]:
    """
    Perform a lightweight connection test to the configured provider.

    Returns a dict with keys ``success``, ``provider``, ``model``, ``message``.
    Does NOT consume significant API quota.
    """
    if config is None:
        config = ProviderConfig()

    if not config.is_configured:
        return {
            "success": False,
            "provider": config.provider,
            "model": config.model,
            "message": "No API key configured.",
        }

    try:
        text, _ = chat(
            [Message("user", "Reply with exactly one word: OK")],
            config=config,
        )
        return {
            "success": True,
            "provider": config.provider,
            "model": config.model,
            "message": f"Connected. Response: {text[:80]}",
        }
    except LLMAuthError as exc:
        return {
            "success": False,
            "provider": config.provider,
            "model": config.model,
            "message": f"Authentication failed: {exc}",
        }
    except LLMRateLimitError as exc:
        return {
            "success": False,
            "provider": config.provider,
            "model": config.model,
            "message": f"Rate limit: {exc}",
        }
    except Exception as exc:
        return {
            "success": False,
            "provider": config.provider,
            "model": config.model,
            "message": f"Error: {type(exc).__name__}: {exc}",
        }
