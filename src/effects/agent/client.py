"""Agno agent factory for LLM-backed classification.

Problem: the classifiers need a configured LLM client without duplicating setup.
Approach: one ProviderConfig entry per provider — adding a new provider means
adding one dict entry. fetch_model_options and build_agent are generic loops
with no provider-specific logic.
Key decision: agent creation is deferred to call time so missing env vars
raise early and clearly instead of silently at import time.
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Callable, Optional

from agno.agent import Agent
from agno.models.google import Gemini
from agno.models.groq import Groq
from groq import Groq as GroqClient

logger = logging.getLogger(__name__)

GROQ_MODEL_ID = "llama-3.3-70b-versatile"
_MIN_CONTEXT_WINDOW = 4096
CLASSIFICATION_TEMPERATURE = 0.0
CLASSIFICATION_SEED = 42


@dataclass(frozen=True)
class ProviderConfig:
    """All information needed to list models and build an agent for one LLM provider.

    Args:
        display_name (str): Human-readable label shown in the UI, e.g. 'Groq'.
        api_key_env (str): Name of the environment variable that holds the API key.
        fetch_models_fn (Callable[[str], list[str]]): Receives the API key and returns
            a sorted list of available model IDs.
        model_class (type): Agno model class to instantiate, e.g. Groq or Gemini.
        fallback_models (tuple[str, ...]): Static list used when the API is unreachable.
    """

    display_name: str
    api_key_env: str
    fetch_models_fn: Callable[[str], list[str]] = field(compare=False, hash=False)
    model_class: type
    fallback_models: tuple[str, ...]


def _fetch_google_models(api_key: str) -> list[str]:
    """Fetches available Gemini models via the google-genai SDK.

    Filters for models that support generateContent and have 'gemini-' prefix.

    Args:
        api_key (str): Google AI Studio API key.

    Returns:
        model_ids (list[str]): sorted list of matching model IDs.
    """
    from google import genai

    client = genai.Client(api_key=api_key)
    return sorted(
        m.name.removeprefix("models/")
        for m in client.models.list()
        if "generateContent" in (m.supported_actions or []) and m.name.removeprefix("models/").startswith("gemini-")
    )


def _fetch_groq_models(api_key: str) -> list[str]:
    """Fetches available Groq text/chat models via the SDK.

    Filters out audio models (context_window < 4096) and content-moderation
    models (id contains 'guard').

    Args:
        api_key (str): Groq API key.

    Returns:
        model_ids (list[str]): sorted list of matching model IDs.
    """
    groq_client = GroqClient(api_key=api_key)
    return sorted(
        m.id
        for m in groq_client.models.list().data
        if getattr(m, "context_window", 0) >= _MIN_CONTEXT_WINDOW and "guard" not in m.id.lower()
    )


PROVIDERS_CONFIG: dict[str, ProviderConfig] = {
    "groq": ProviderConfig(
        display_name="Groq",
        api_key_env="GROQ_API_KEY",
        fetch_models_fn=_fetch_groq_models,
        model_class=Groq,
        fallback_models=(
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "gemma2-9b-it",
            "mixtral-8x7b-32768",
        ),
    ),
    "google": ProviderConfig(
        display_name="Google Gemini",
        api_key_env="GOOGLE_API_KEY",
        fetch_models_fn=_fetch_google_models,
        model_class=Gemini,
        fallback_models=(
            "gemini-3.5-flash",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.5-pro",
        ),
    ),
}

# Derived from PROVIDERS_CONFIG so the UI selectbox stays in sync automatically.
PROVIDERS: tuple[tuple[str, str], ...] = tuple((pid, cfg.display_name) for pid, cfg in PROVIDERS_CONFIG.items())


def _format_model_name(model_id: str) -> str:
    """Converts a raw model ID into a human-readable label.

    Args:
        model_id (str): Raw model ID, e.g. 'llama-3.3-70b-versatile'.

    Returns:
        label (str): Title-cased label, e.g. 'Llama 3.3 70B Versatile'.
    """
    return model_id.replace("/", " ").replace("-", " ").replace("_", " ").title()


def fetch_model_options(provider_id: str) -> dict[str, str]:
    """Returns available models for the given provider as id → display name.

    Falls back to a static list if the key is missing or the SDK call fails.

    Args:
        provider_id (str): Provider identifier, e.g. 'groq'.

    Returns:
        model_options (dict[str, str]): Mapping of model ID to human-readable label.

    Raises:
        ValueError: if provider_id is not registered in PROVIDERS_CONFIG.
    """
    if provider_id not in PROVIDERS_CONFIG:
        raise ValueError(f"Unknown provider: {provider_id!r}")

    config = PROVIDERS_CONFIG[provider_id]
    api_key = os.environ.get(config.api_key_env)

    if not api_key:
        logger.warning("%s not set — using fallback model list.", config.api_key_env)
        return {m: _format_model_name(m) for m in config.fallback_models}

    try:
        return {mid: _format_model_name(mid) for mid in config.fetch_models_fn(api_key)}
    except Exception as exc:
        logger.warning("Could not fetch %s models (%s) — using fallback list.", provider_id, exc)
        return {m: _format_model_name(m) for m in config.fallback_models}


def build_agent(
    provider_id: str = "groq",
    model_id: str = GROQ_MODEL_ID,
    tools: Optional[list] = None,
    description: Optional[str] = None,
    instructions: Optional[list] = None,
    expected_output: Optional[str] = None,
    request_params: Optional[dict] = None,
) -> Agent:
    """Creates an Agno Agent configured with the given provider and model.

    Temperature is pinned to 0 and the seed is fixed so classification stays deterministic:
    a labelling task wants stable output, not creative variation.

    Args:
        provider_id (str): Provider identifier, e.g. 'groq'.
        model_id (str): Model identifier to use.
        tools (Optional[list]): Agno-compatible tool callables to bind to the agent.
        description (Optional[str]): Agent persona, rendered as raw text atop the system prompt.
        instructions (Optional[list]): Ordered steps, rendered by Agno inside an
            <instructions> block. Must be a list — Agno ignores tuples here.
        expected_output (Optional[str]): Output contract, rendered inside an
            <expected_output> block.
        request_params (Optional[dict]): Extra provider request parameters, e.g.
            {'response_format': {'type': 'json_object'}} to force valid JSON output.

    Returns:
        agent (Agent): Configured Agno Agent ready to call .run().

    Raises:
        ValueError: if provider_id is unknown or the API key env var is not set.
    """
    if provider_id not in PROVIDERS_CONFIG:
        raise ValueError(f"Unknown provider: {provider_id!r}")

    config = PROVIDERS_CONFIG[provider_id]
    api_key = os.environ.get(config.api_key_env)

    if not api_key:
        raise ValueError(f"{config.api_key_env} is not set in the environment.")

    model = config.model_class(
        id=model_id,
        api_key=api_key,
        temperature=CLASSIFICATION_TEMPERATURE,
        seed=CLASSIFICATION_SEED,
        request_params=request_params,
    )
    return Agent(
        model=model,
        tools=tools or [],
        description=description,
        instructions=instructions,
        expected_output=expected_output,
    )
