"""LLM transport: agent construction, API calls, and retry with backoff.

Problem: classification needs one place that owns the API boundary — building the
Agno agent, making the call, detecting rate limits across providers, and retrying
with exponential backoff — kept separate from prompt building and result caching.
Approach: _get_agent / _get_json_agent cache one agent per active model; _call_agent
makes a single call and raises _RateLimitError on rate-limit signals; _call_agent_json
and _classify_with_retry add retry. Rate-limit and progress state live in runtime.
Key decision: agents are built lazily on first call so a missing API key fails loudly
at call time, not silently at import time.
"""

import json as _json
import logging
import re
import time
from functools import lru_cache

from agno.agent import Agent
from agno.exceptions import ModelProviderError

from src.effects.agent import runtime
from src.effects.agent.client import build_agent
from src.effects.agent.labels import _normalize

logger = logging.getLogger(__name__)

_RATE_LIMIT_FALLBACK_DELAY_S = 30.0
_RATE_LIMIT_STATUSES = frozenset({429, 529})
_ERROR_PAYLOAD_PREVIEW_LEN = 120


class _RateLimitError(Exception):
    """Raised when the LLM API returns a rate-limit error, carrying the retry delay."""

    def __init__(self, retry_seconds: float, payload: str) -> None:
        """Initialises the error with the delay and a truncated payload for logging.

        Args:
            retry_seconds (float): seconds to wait before retrying, from the API response.
            payload (str): truncated raw response body for debugging.
        """
        super().__init__(f"Rate limit — retry in {retry_seconds}s: {payload}")
        self.retry_seconds = retry_seconds


def _coerce_content(content: object) -> str:
    """Collapses Agno response content into a single string.

    Agno may return .content as a string, None, or a list of parts; this maps all
    three to a plain string so callers don't repeat the isinstance check.

    Args:
        content (object): raw .content from an Agno RunOutput.

    Returns:
        text (str): content as a single string ('' when None or empty).
    """
    if isinstance(content, list):
        return " ".join(str(part) for part in content)
    return content or ""


@lru_cache(maxsize=None)
def _get_agent() -> Agent:
    """Returns a shared Agent instance, built once per active model.

    Cache is invalidated by runtime.set_model whenever the user switches models.

    Returns:
        agent (Agent): singleton Agno Agent for the current active model.
    """
    provider_id, model_id = runtime.get_active_model()
    return build_agent(provider_id=provider_id, model_id=model_id)


@lru_cache(maxsize=None)
def _get_json_agent() -> Agent:
    """Returns a shared Agent that forces valid JSON output, built once per active model.

    Groq honours response_format={'type': 'json_object'} to guarantee syntactically valid
    JSON; other providers (e.g. Gemini) get a plain agent, since the param is Groq-specific.
    Cache is invalidated by runtime.set_model whenever the user switches models.

    Returns:
        agent (Agent): singleton Agno Agent configured for JSON output.
    """
    provider_id, model_id = runtime.get_active_model()
    request_params = {"response_format": {"type": "json_object"}} if provider_id == "groq" else None
    return build_agent(provider_id=provider_id, model_id=model_id, request_params=request_params)


runtime.register_cache_clearer(_get_agent.cache_clear)
runtime.register_cache_clearer(_get_json_agent.cache_clear)


def _retry_seconds_from_text(text: str) -> float:
    """Extracts a retry-after delay in seconds from a provider rate-limit message.

    Handles both shapes seen across providers: Google's JSON 'retryDelay' field and
    free-text 'try again in 12.3s' messages (Groq). Falls back to a fixed delay when
    no value can be parsed.

    Args:
        text (str): raw error payload or message string from the provider.

    Returns:
        retry_seconds (float): seconds to wait before retrying.
    """
    try:
        return float(_json.loads(text)["error"]["details"][-1]["retryDelay"].rstrip("s"))
    except Exception:
        match = re.search(r"try again in ([\d.]+)\s*s", text, re.IGNORECASE)
        return float(match.group(1)) if match else _RATE_LIMIT_FALLBACK_DELAY_S


def _call_agent(prompt: str, agent: Agent | None = None) -> str:
    """Makes a single LLM call and raises _RateLimitError on rate-limit signals.

    Detects rate limits in a provider-agnostic way: Groq (and other OpenAI-style
    providers) surface them as an Agno ModelProviderError with status 429/529, while
    Gemini returns the error as a JSON payload in the response content. Both paths
    converge on _RateLimitError so the retry logic stays uniform.

    Args:
        prompt (str): classification prompt to send to the agent.
        agent (Agent | None): specific agent to use; defaults to the shared text agent.

    Returns:
        content (str): raw text content from the LLM response.

    Raises:
        _RateLimitError: if the provider signalled a rate limit (by exception or payload).
    """
    try:
        response = (agent or _get_agent()).run(input=prompt)
    except ModelProviderError as exc:
        if getattr(exc, "status_code", None) in _RATE_LIMIT_STATUSES:
            message = str(getattr(exc, "message", exc))
            raise _RateLimitError(
                retry_seconds=_retry_seconds_from_text(message),
                payload=message[:_ERROR_PAYLOAD_PREVIEW_LEN],
            ) from exc
        raise

    content = _coerce_content(response.content)
    if content.strip().startswith("{") and ("error" in content.lower() or "quota" in content.lower()):
        raise _RateLimitError(
            retry_seconds=_retry_seconds_from_text(content),
            payload=content[:_ERROR_PAYLOAD_PREVIEW_LEN],
        )
    return content


def _call_agent_json(
    prompt: str,
    max_retries: int = 3,
    base_delay: float = 1.0,
    _attempt: int = 0,
) -> dict:
    """Calls the agent and returns a parsed JSON dict, with retry on rate limit or parse error.

    Args:
        prompt (str): classification prompt that instructs the LLM to return a JSON object.
        max_retries (int): total attempts before giving up. Default: 3.
        base_delay (float): base sleep duration in seconds for exponential backoff. Default: 1.0.
        _attempt (int): current attempt index (internal, do not pass).

    Returns:
        parsed (dict): parsed JSON response dict, or empty dict after exhaustion.
    """
    if _attempt >= max_retries:
        logger.error("JSON LLM call failed after %d retries — returning empty dict", max_retries)
        return {}
    try:
        content = _call_agent(prompt=prompt, agent=_get_json_agent())
        cleaned = content.strip()
        if cleaned.startswith("```"):
            cleaned = "\n".join(cleaned.split("\n")[1:])
            cleaned = cleaned.rsplit("```", 1)[0].strip()
        return _json.loads(cleaned)
    except _RateLimitError as exc:
        runtime.mark_rate_limited()
        logger.warning("JSON LLM attempt %d rate limited — sleeping %.0fs", _attempt + 1, exc.retry_seconds)
        time.sleep(exc.retry_seconds + 1)
        return _call_agent_json(
            prompt=prompt,
            max_retries=max_retries,
            base_delay=base_delay,
            _attempt=_attempt + 1,
        )
    except Exception as exc:
        logger.warning("JSON LLM attempt %d failed (%s) — retrying", _attempt + 1, exc)
        time.sleep(base_delay * (2**_attempt))
        return _call_agent_json(
            prompt=prompt,
            max_retries=max_retries,
            base_delay=base_delay,
            _attempt=_attempt + 1,
        )


def _classify_with_retry(
    prompt: str,
    allowed: frozenset[str],
    fallback: str,
    max_retries: int = 3,
    base_delay: float = 1.0,
    _attempt: int = 0,
) -> str:
    """Retries _call_agent with exponential backoff; returns fallback after exhaustion.

    Args:
        prompt (str): classification prompt to send to the agent.
        allowed (frozenset[str]): set of valid label strings.
        fallback (str): label to return when all retries fail.
        max_retries (int): total attempts before giving up. Default: 3.
        base_delay (float): base sleep duration in seconds. Default: 1.0.
        _attempt (int): current attempt index (internal, do not pass).

    Returns:
        label (str): normalized label from allowed, or fallback.
    """
    if _attempt >= max_retries:
        logger.error("LLM call failed after %d retries — falling back to %r", max_retries, fallback)
        return fallback
    try:
        content = _call_agent(prompt=prompt)
        return _normalize(value=content, allowed=allowed, fallback=fallback)
    except _RateLimitError as exc:
        runtime.mark_rate_limited()
        logger.warning("LLM attempt %d rate limited — sleeping %.0fs", _attempt + 1, exc.retry_seconds)
        time.sleep(exc.retry_seconds + 1)
        return _classify_with_retry(
            prompt=prompt,
            allowed=allowed,
            fallback=fallback,
            max_retries=max_retries,
            base_delay=base_delay,
            _attempt=_attempt + 1,
        )
    except Exception as exc:
        logger.warning("LLM attempt %d failed (%s) — retrying", _attempt + 1, exc)
        time.sleep(base_delay * (2**_attempt))
        return _classify_with_retry(
            prompt=prompt,
            allowed=allowed,
            fallback=fallback,
            max_retries=max_retries,
            base_delay=base_delay,
            _attempt=_attempt + 1,
        )
