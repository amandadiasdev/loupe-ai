"""Label utilities for LLM classification: prompt fragments and normalisation.

Problem: classifiers need to render the allowed label set into a prompt, attach an
optional diff section, and coerce a raw LLM string back to a valid label.
Approach: three small pure functions, free of any LLM call or I/O, so they can be
unit-tested in isolation and reused by every classifier.
"""

import logging
import re
from difflib import get_close_matches

logger = logging.getLogger(__name__)

_FUZZY_MATCH_CUTOFF = 0.6
_REASONING_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def _strip_reasoning(value: str) -> str:
    """Removes <think>...</think> reasoning blocks emitted by reasoning models.

    Some models (e.g. Groq's reasoning variants) prepend their chain-of-thought
    wrapped in <think> tags before the actual answer. Without removing it, the whole
    blob is treated as the label, never matches, and the classifier wrongly falls back.

    Args:
        value (str): raw string returned by the LLM, possibly containing a reasoning block.

    Returns:
        cleaned (str): value with any reasoning block removed.
    """
    cleaned = _REASONING_BLOCK.sub("", value)
    return cleaned


def _allowed_str(allowed: frozenset[str]) -> str:
    """Returns a sorted, comma-separated string of allowed labels for use in prompts.

    Args:
        allowed (frozenset[str]): set of valid label strings.

    Returns:
        label_list (str): e.g. 'bug fix, documentation, feature, other, refactoring, test'.
    """
    return ", ".join(sorted(allowed, key=str))


def _diff_section(diff_hunk: str) -> str:
    """Formats the diff hunk as a prompt section, or returns empty string if absent.

    Args:
        diff_hunk (str): raw diff context string, may be empty.

    Returns:
        section (str): formatted diff block ready to embed in a prompt, or ''.
    """
    return f"Diff context:\n{diff_hunk}\n\n" if diff_hunk else ""


def _normalize(value: str, allowed: frozenset[str], fallback: str) -> str:
    """Normalizes a raw LLM response to the closest allowed label.

    Args:
        value (str): raw string returned by the LLM.
        allowed (frozenset[str]): set of valid label strings.
        fallback (str): value to return when no match is found.

    Returns:
        label (str): a value guaranteed to be in allowed, or the fallback.
    """
    cleaned = _strip_reasoning(value).strip().lower()
    if cleaned in allowed:
        return cleaned
    matches = get_close_matches(cleaned, allowed, n=1, cutoff=_FUZZY_MATCH_CUTOFF)
    if matches:
        return matches[0]
    logger.warning("LLM returned unexpected label %r — falling back to %r", cleaned, fallback)
    return fallback
