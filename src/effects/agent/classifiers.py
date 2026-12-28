"""LLM-backed classification functions for PR enrichment.

Problem: raw PR data lacks the semantic labels (project type, contribution
nature, description clarity, comment type) needed for the analysis reports.
Approach: the pipeline enriches each record via enrich_record, which makes two
LLM calls — classify_project_type (cached per repo_name) and
_classify_record_labels, a single JSON call returning contribution nature,
description clarity, and comment type together. Standalone single-label
classifiers (classify_contribution_nature, evaluate_description_clarity) remain
for the CLI's one-off classification commands. Every result is validated against
an explicit allowed set and memoized with lru_cache so identical inputs never hit
the API twice within the same process.

This module owns prompt building and disk-cache orchestration. The neighbouring
modules own the other concerns: transport.py the LLM calls and retry, runtime.py
the mutable model/counter/rate-limit state, and labels.py the pure label helpers.
The runtime and transport names re-exported below keep existing import paths
(runner, gui, health) working unchanged.
"""

import logging
from dataclasses import fields
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from src.core.constants import CLARITY_LEVELS, COMMENT_TYPES, CONTRIBUTION_NATURES, PROJECT_TYPES
from src.core.types import EnrichedPRComment, PRCommentRecord
from src.effects.agent.labels import _allowed_str, _diff_section, _normalize
from src.effects.agent.runtime import (
    current_model_id,
    log_llm_progress,
    register_cache_clearer,
)
from src.effects.agent.transport import _call_agent_json, _classify_with_retry
from src.effects.hashing import hash_bytes
from src.effects.persistence import load_llm_response, save_llm_response

# Re-exported for backward-compatible import paths used by other modules and tests.
from src.effects.agent.runtime import get_active_model, reset_llm_counter, set_model, was_rate_limited  # noqa: F401
from src.effects.agent.transport import _RateLimitError, _call_agent, _retry_seconds_from_text  # noqa: F401

logger = logging.getLogger(__name__)

_LLM_CACHE_DIR = Path("cache/llm")
_BODY_DEBUG_PREVIEW_LEN = 40
_LRU_CACHE_MAX_SIZE = 4096


def _classify(prompt: str, allowed: frozenset[str], fallback: str, name: str = "label") -> str:
    """Checks cache, calls LLM on miss, persists the result, and returns a validated label.

    Args:
        prompt (str): instruction sent to the LLM.
        allowed (frozenset[str]): set of valid label strings.
        fallback (str): value to return when the LLM response cannot be matched.
        name (str): classifier name used in log output. Default: 'label'.

    Returns:
        label (str): a value guaranteed to be in allowed, or the fallback.
    """
    cache_key = hash_bytes(f"{current_model_id()}:{prompt}".encode())
    cached = load_llm_response(key=cache_key, cache_dir=_LLM_CACHE_DIR)
    if cached is not None:
        return cached

    log_llm_progress()
    label = _classify_with_retry(prompt=prompt, allowed=allowed, fallback=fallback)
    logger.info("%s → %r", name, label)

    if label != fallback:
        save_llm_response(key=cache_key, value=label, cache_dir=_LLM_CACHE_DIR)
    return label


@lru_cache(maxsize=_LRU_CACHE_MAX_SIZE)
def classify_project_type(repo_name: str) -> str:
    """Classifies a GitHub repository into a project type category.

    Args:
        repo_name (str): full repository name, e.g. 'owner/repo'.

    Returns:
        project_type (str): one of — library, application, tool, framework,
            data, devops, other.
    """
    prompt = (
        f"Classify the GitHub repository '{repo_name}' into exactly one of these "
        f"categories: {_allowed_str(PROJECT_TYPES)}. "
        "Reply with the category name only. No punctuation, no explanation, no extra words."
    )
    logger.debug("llm call classify_project_type %r", repo_name)
    return _classify(prompt, PROJECT_TYPES, fallback="other", name="project_type")


@lru_cache(maxsize=_LRU_CACHE_MAX_SIZE)
def classify_contribution_nature(pr_title: str, pr_body: str, diff_hunk: str = "") -> str:
    """Classifies the nature of a pull request contribution.

    Args:
        pr_title (str): title of the pull request.
        pr_body (str): body/description of the pull request.
        diff_hunk (str): diff context from the dataset, if available.

    Returns:
        contribution_nature (str): one of — bug fix, feature, documentation,
            refactoring, test, other.
    """
    prompt = (
        f"Given this pull request:\nTitle: {pr_title}\nDescription: {pr_body}\n\n"
        f"{_diff_section(diff_hunk)}"
        f"Classify its contribution nature into exactly one of: {_allowed_str(CONTRIBUTION_NATURES)}. "
        "Reply with the category name only. No punctuation, no explanation, no extra words."
    )
    logger.debug("llm call classify_contribution_nature %r", pr_title)
    return _classify(prompt, CONTRIBUTION_NATURES, fallback="other", name="contribution_nature")


@lru_cache(maxsize=_LRU_CACHE_MAX_SIZE)
def evaluate_description_clarity(pr_body: str, diff_hunk: str = "") -> str:
    """Evaluates how clearly a pull request description explains the change.

    Args:
        pr_body (str): body/description of the pull request.
        diff_hunk (str): diff context from the dataset, if available.

    Returns:
        clarity_level (str): one of — insufficient, basic, good, excellent.
    """
    prompt = (
        f"Evaluate the clarity of this pull request description:\n\n{pr_body}\n\n"
        f"{_diff_section(diff_hunk)}"
        f"Classify it as exactly one of: {_allowed_str(CLARITY_LEVELS)}. "
        "excellent = detailed explanation with context, motivation, and impact; "
        "good = clear explanation of what and why, minor gaps; "
        "basic = minimal explanation, missing context or motivation; "
        "insufficient = missing, one-liner, or uninformative. "
        "Reply with the category name only. No punctuation, no explanation, no extra words."
    )
    logger.debug("llm call evaluate_description_clarity %r...", pr_body[:_BODY_DEBUG_PREVIEW_LEN])
    return _classify(prompt, CLARITY_LEVELS, fallback="insufficient", name="clarity")


def _extract_repo_name(html_url: str | None) -> str:
    """Extracts the 'owner/repo' slug from a GitHub html_url, or returns ''.

    Args:
        html_url (str | None): full GitHub URL, e.g. 'https://github.com/owner/repo/pull/1'.

    Returns:
        repo_name (str): 'owner/repo' string, or '' if the URL is missing or unparseable.
    """
    parts = urlparse(html_url or "").path.strip("/").split("/")
    owner, repo, *_ = parts if len(parts) >= 2 else ["", ""]
    return f"{owner}/{repo}" if owner else ""


@lru_cache(maxsize=_LRU_CACHE_MAX_SIZE)
def _classify_record_labels(pr_body: str, diff_hunk: str) -> tuple[str, str, str]:
    """Makes one LLM call returning contribution_nature, description_clarity, and comment_type.

    Replaces three separate classifier calls per record with a single JSON request,
    reducing API calls from ~2 to ~1 per record (project_type remains cached by repo_name).

    Args:
        pr_body (str): comment body text.
        diff_hunk (str): diff context string, may be empty.

    Returns:
        labels (tuple[str, str, str]): (contribution_nature, description_clarity, comment_type).
    """
    prompt = (
        "Analyze the following pull request comment and classify it.\n\n"
        f"Comment: {pr_body}\n\n"
        f"{_diff_section(diff_hunk)}"
        "Return a JSON object with EXACTLY these three keys. Each value must be taken ONLY "
        "from that key's own list — never put a value from one list into another key:\n"
        f'- "contribution_nature": one of [{_allowed_str(CONTRIBUTION_NATURES)}]\n'
        f'- "description_clarity": one of [{_allowed_str(CLARITY_LEVELS)}] '
        "(excellent=detailed with context/motivation/impact; good=clear what+why; "
        "basic=minimal, missing context; insufficient=missing/one-liner)\n"
        f'- "comment_type": one of [{_allowed_str(COMMENT_TYPES)}] '
        "(approval=LGTM/looks good; change-request=asks for changes; question=asks something; "
        "nitpick=minor style; discussion=open-ended; other=none of the above)\n\n"
        "Respond with only this JSON object and nothing else:\n"
        '{"contribution_nature": "...", "description_clarity": "...", "comment_type": "..."}'
    )
    cache_key = hash_bytes(f"{current_model_id()}:record_labels:{prompt}".encode())
    cached_raw = load_llm_response(key=cache_key, cache_dir=_LLM_CACHE_DIR)
    if cached_raw is not None:
        parts = cached_raw.split("|", 2)
        if len(parts) == 3:
            return parts[0], parts[1], parts[2]

    log_llm_progress()
    raw = _call_agent_json(prompt=prompt)
    nature = _normalize(value=raw.get("contribution_nature", ""), allowed=CONTRIBUTION_NATURES, fallback="other")
    clarity = _normalize(value=raw.get("description_clarity", ""), allowed=CLARITY_LEVELS, fallback="insufficient")
    comment_type = _normalize(value=raw.get("comment_type", ""), allowed=COMMENT_TYPES, fallback="other")

    # Persisting only when the call returned data; an empty dict means every retry failed,
    # so caching it would freeze the fallback labels and block reclassification on a rerun.
    if raw:
        save_llm_response(key=cache_key, value=f"{nature}|{clarity}|{comment_type}", cache_dir=_LLM_CACHE_DIR)
    logger.info("record_labels → nature=%r clarity=%r comment_type=%r", nature, clarity, comment_type)
    return nature, clarity, comment_type


@lru_cache(maxsize=_LRU_CACHE_MAX_SIZE)
def enrich_record(record: PRCommentRecord) -> EnrichedPRComment:
    """Enriches a PRCommentRecord with four semantic classifications via LLM.

    project_type is classified once per unique repo (cached by repo_name).
    contribution_nature, description_clarity, and comment_type are classified
    together in a single LLM call per unique (body, diff_hunk) pair.

    Args:
        record (PRCommentRecord): raw record from the ingestion pipeline.

    Returns:
        enriched (EnrichedPRComment): record with project_type, contribution_nature,
            description_clarity, and comment_type populated.
    """
    repo_name = _extract_repo_name(record.html_url)

    if not repo_name:
        logger.warning("html_url missing or unparseable (%r) — project_type forced to 'other'", record.html_url)
        project_type = "other"
    else:
        project_type = classify_project_type(repo_name=repo_name)

    body = record.body or ""
    diff_hunk = record.diff_hunk or ""

    contribution_nature, description_clarity, comment_type = _classify_record_labels(pr_body=body, diff_hunk=diff_hunk)

    parent_values = {f.name: getattr(record, f.name) for f in fields(PRCommentRecord)}

    return EnrichedPRComment(
        **parent_values,
        project_type=project_type,
        contribution_nature=contribution_nature,
        description_clarity=description_clarity,
        comment_type=comment_type,
    )


# Registering every cached function so runtime.set_model invalidates them on a model switch.
register_cache_clearer(classify_project_type.cache_clear)
register_cache_clearer(classify_contribution_nature.cache_clear)
register_cache_clearer(evaluate_description_clarity.cache_clear)
register_cache_clearer(_classify_record_labels.cache_clear)
register_cache_clearer(enrich_record.cache_clear)
