"""Runtime state and observability for the LLM classification layer.

Problem: the classifier and transport modules share a small amount of mutable
process state — the active model, an LLM call counter, and a rate-limit flag — plus
several lru_cache instances that must all be invalidated together when the user
switches models.
Approach: this module owns that state behind small accessor functions and keeps a
registry of cache-clearing callbacks. Each cached function registers its cache_clear
here, so set_model can invalidate every cache without importing the modules that
define them — which would create an import cycle.
Caveat: the state is process-global; under a multi-session host (e.g. Streamlit)
every session shares it, so a model switch in one session affects the others.
"""

import logging
from collections import deque
from typing import Callable

from src.effects.agent.client import GROQ_MODEL_ID

logger = logging.getLogger(__name__)

_current_model_id: str = GROQ_MODEL_ID
_current_provider_id: str = "groq"
_llm_call_counter: int = 0
_llm_call_total: int = 0
_rate_limit_hit: bool = False
_cache_clearers: list[Callable[[], None]] = []


def register_cache_clearer(clearer: Callable[[], None]) -> None:
    """Registers a cache_clear callback to be invoked whenever the active model changes.

    Args:
        clearer (Callable[[], None]): zero-argument callable, typically an lru_cache
            function's .cache_clear method.

    Returns: None
    """
    _cache_clearers.append(clearer)


def current_model_id() -> str:
    """Returns the active model id, used as part of the disk cache key.

    Returns:
        model_id (str): currently active model identifier.
    """
    return _current_model_id


def get_active_model() -> tuple[str, str]:
    """Returns the currently active (provider_id, model_id) for LLM calls.

    Reflects the last set_model call, or the Groq defaults if set_model was never
    called. Lets other agents in this layer (e.g. the health agent) build their own
    agent on the model the user selected, instead of silently using build_agent's
    defaults.

    Returns:
        active (tuple[str, str]): (provider_id, model_id) currently in effect.
    """
    return _current_provider_id, _current_model_id


def set_model(model_id: str, provider_id: str = "groq") -> None:
    """Updates the active LLM model and provider, then invalidates every registered cache.

    Must be called before run_pipeline when the user selects a different model.
    Running every registered cache_clear forces the next call to rebuild the agent
    and reclassify with the new model_id and provider_id.

    Args:
        model_id (str): Model identifier to activate.
        provider_id (str): Provider identifier, e.g. 'groq' or 'google'.

    Returns: None
    """
    global _current_model_id, _current_provider_id
    _current_model_id = model_id
    _current_provider_id = provider_id
    # Clearing every registered lru_cache so the next call rebuilds with the new model.
    deque(map(lambda clearer: clearer(), _cache_clearers), maxlen=0)
    logger.debug("LLM model switched to %r (provider=%r)", model_id, provider_id)


def reset_llm_counter(total: int = 0) -> None:
    """Resets the LLM call counter and sets the expected total for this analysis.

    Args:
        total (int): estimated total LLM calls for this run (0 = unknown). Default: 0.

    Returns: None
    """
    global _llm_call_counter, _llm_call_total, _rate_limit_hit
    _llm_call_counter = 0
    _llm_call_total = total
    _rate_limit_hit = False
    suffix = f" — up to ~{total} calls expected" if total else ""
    logger.info("Starting new analysis%s", suffix)


def was_rate_limited() -> bool:
    """Returns True if at least one rate-limit error occurred during the last pipeline run.

    Returns:
        hit (bool): True if a rate-limit was encountered.
    """
    return _rate_limit_hit


def mark_rate_limited() -> None:
    """Records that a rate-limit error occurred during the current run.

    Returns: None
    """
    global _rate_limit_hit
    _rate_limit_hit = True


def log_llm_progress() -> None:
    """Increments the LLM call counter and logs the current progress.

    Returns: None
    """
    global _llm_call_counter
    _llm_call_counter += 1
    progress = f"#{_llm_call_counter} / ~{_llm_call_total}" if _llm_call_total else f"#{_llm_call_counter}"
    logger.info("LLM call %s", progress)
