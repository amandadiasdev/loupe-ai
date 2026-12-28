"""Tests for src/effects/agent/classifiers.py.

Verifies that lru_cache prevents duplicate LLM calls for identical inputs,
and that _normalize handles exact matches, fuzzy typos, and invalid responses.
Also verifies that enrich_record correctly derives classifier inputs from a
PRCommentRecord and returns a fully populated EnrichedPRComment.
Uses MagicMock to simulate the agent — no real API call is made.
"""

import os
from unittest.mock import MagicMock, patch

import pytest
from agno.exceptions import ModelProviderError

from src.core.types import EnrichedPRComment, PRCommentRecord
from src.effects.agent.classifiers import (
    _RateLimitError,
    _call_agent,
    _classify_record_labels,
    _classify_with_retry,
    _normalize,
    _retry_seconds_from_text,
    classify_contribution_nature,
    classify_project_type,
    enrich_record,
    evaluate_description_clarity,
)

_SAMPLE_ALLOWED = frozenset({"library", "application", "tool", "framework", "other"})


def test_normalize_exact_match() -> None:
    """_normalize must return the value unchanged when it matches exactly.

    Args: none

    Returns: None
    """
    result = _normalize("library", _SAMPLE_ALLOWED, fallback="other")
    assert result == "library"


def test_normalize_strips_whitespace_and_lowercases() -> None:
    """_normalize must clean leading/trailing spaces and uppercase before matching.

    Args: none

    Returns: None
    """
    result = _normalize("  Library  ", _SAMPLE_ALLOWED, fallback="other")
    assert result == "library"


def test_normalize_fuzzy_typo() -> None:
    """_normalize must recover from a single-character typo via fuzzy matching.

    Args: none

    Returns: None
    """
    result = _normalize("lybrary", _SAMPLE_ALLOWED, fallback="other")
    assert result == "library"


def test_normalize_unrecognized_response_returns_fallback() -> None:
    """_normalize must return the fallback when no close match exists.

    Args: none

    Returns: None
    """
    result = _normalize("this is a library project", _SAMPLE_ALLOWED, fallback="other")
    assert result == "other"


def test_normalize_completely_unrelated_returns_fallback() -> None:
    """_normalize must return the fallback for a response with no resemblance.

    Args: none

    Returns: None
    """
    result = _normalize("i have no idea what this is", _SAMPLE_ALLOWED, fallback="other")
    assert result == "other"


def test_normalize_strips_reasoning_block() -> None:
    """_normalize must drop a <think>...</think> block and match the trailing label.

    Args: none

    Returns: None
    """
    response = "<think>\nokay, golang/go is the go language, so it is a library.\n</think>\n\nlibrary"
    result = _normalize(response, _SAMPLE_ALLOWED, fallback="other")
    assert result == "library"


def _make_mock_agent(response_text: str) -> MagicMock:
    """Builds a mock agent whose .run() returns a fake response.

    Args:
        response_text (str): text the mock agent will return.

    Returns:
        mock_agent (MagicMock): agent with a pre-configured .run() method.
    """
    mock_response = MagicMock()
    mock_response.content = response_text
    mock_agent = MagicMock()
    mock_agent.run.return_value = mock_response
    return mock_agent


def _llm_boundary(mock_agent: MagicMock, cache_dir):
    """Patches the two real LLM boundaries: the agent and the disk cache directory.

    Mocking at the agent level keeps the real _classify / _normalize / disk-cache
    logic running; only the external API call is replaced.
    Redirecting _LLM_CACHE_DIR to an isolated tmp_path prevents stale disk entries
    from affecting call counts without bypassing the actual cache logic.

    Args:
        mock_agent (MagicMock): agent stub whose .run() returns a preset response.
        cache_dir: temporary directory path injected by the tmp_path fixture.

    Returns:
        context manager with both patches active.
    """
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        with (
            patch("src.effects.agent.transport._get_agent", return_value=mock_agent),
            patch("src.effects.agent.transport._get_json_agent", return_value=mock_agent),
            patch("src.effects.agent.classifiers._LLM_CACHE_DIR", cache_dir),
        ):
            yield

    return _ctx()


@pytest.mark.parametrize(
    "response, fn, call",
    [
        (
            "application",
            classify_project_type,
            lambda: classify_project_type(repo_name="microsoft/vscode"),
        ),
        (
            "bug fix",
            classify_contribution_nature,
            lambda: classify_contribution_nature(pr_title="Fix crash", pr_body="App crashes on login"),
        ),
        (
            "insufficient",
            evaluate_description_clarity,
            lambda: evaluate_description_clarity(pr_body="Fixed the bug."),
        ),
    ],
)
def test_cache_prevents_duplicate_llm_calls(tmp_path, response, fn, call) -> None:
    """Each classifier must call agent.run() exactly once for repeated identical args.

    lru_cache absorbs the second call, so the LLM is never hit twice for the same input.

    Args:
        tmp_path: isolated cache directory injected by pytest.
        response (str): label the mock agent will return.
        fn: cached classifier function under test.
        call: zero-argument callable that invokes fn with fixed test inputs.

    Returns: None
    """
    fn.cache_clear()
    mock_agent = _make_mock_agent(response)

    with _llm_boundary(mock_agent, tmp_path):
        result_1 = call()
        result_2 = call()

    assert result_1 == response
    assert result_2 == response
    mock_agent.run.assert_called_once()
    fn.cache_clear()


def _make_pr_record(**kwargs) -> PRCommentRecord:
    """Builds a PRCommentRecord with sensible defaults for testing.

    Args:
        **kwargs: field overrides applied on top of defaults.

    Returns:
        record (PRCommentRecord): immutable test record.
    """
    defaults = {
        "id": 1,
        "body": "Fix the login bug so users can authenticate correctly",
        "user": "alice",
        "html_url": "https://github.com/owner/my-lib/pull/42",
        "commit_id": "abc123",
        "path": "src/auth.py",
        "line": 10,
        "author_association": "CONTRIBUTOR",
    }
    return PRCommentRecord(**{**defaults, **kwargs})


def _mock_classifiers(
    project_type: str = "library",
    nature: str = "bug fix",
    clarity: str = "good",
    comment_type: str = "other",
):
    """Patches the classifier functions with fixed return values.

    Use this for tests that verify structure, not LLM output — avoids Groq API calls.
    Tests that validate that output values belong to the allowed sets should call
    enrich_record directly (no patch) so the real LLM pipeline runs.

    Args:
        project_type (str): value returned by classify_project_type.
        nature (str): contribution_nature in the unified record labels tuple.
        clarity (str): description_clarity in the unified record labels tuple.
        comment_type (str): comment_type in the unified record labels tuple.

    Returns:
        context manager wrapping both patches.
    """
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        with (
            patch("src.effects.agent.classifiers.classify_project_type", return_value=project_type),
            patch(
                "src.effects.agent.classifiers._classify_record_labels",
                return_value=(nature, clarity, comment_type),
            ),
        ):
            yield

    return _ctx()


def test_enrich_record_returns_enriched_record() -> None:
    """enrich_record must return an EnrichedPRComment instance.

    Args: none

    Returns: None
    """
    record = _make_pr_record()
    with _mock_classifiers():
        result = enrich_record(record=record)
    assert isinstance(result, EnrichedPRComment)


def test_enrich_record_preserves_all_parent_fields() -> None:
    """enrich_record must carry every PRCommentRecord field into the result unchanged.

    Args: none

    Returns: None
    """
    record = _make_pr_record()
    with _mock_classifiers():
        result = enrich_record(record=record)
    assert result.id == record.id
    assert result.body == record.body
    assert result.user == record.user
    assert result.html_url == record.html_url
    assert result.commit_id == record.commit_id
    assert result.path == record.path
    assert result.line == record.line
    assert result.author_association == record.author_association


@pytest.mark.skipif(not os.environ.get("GROQ_API_KEY"), reason="GROQ_API_KEY not set")
def test_enrich_record_fills_valid_classification_fields() -> None:
    """enrich_record must populate the three classification fields with values from the allowed sets.

    Makes a real LLM call to validate the full pipeline — from prompt to _normalize.
    Skipped when GROQ_API_KEY is absent.

    Args: none

    Returns: None
    """
    from src.core.constants import CLARITY_LEVELS, COMMENT_TYPES, CONTRIBUTION_NATURES, PROJECT_TYPES

    record = _make_pr_record()
    result = enrich_record(record=record)
    assert result.project_type in PROJECT_TYPES
    assert result.contribution_nature in CONTRIBUTION_NATURES
    assert result.description_clarity in CLARITY_LEVELS
    assert result.comment_type in COMMENT_TYPES


def test_enrich_record_derives_repo_name_from_html_url() -> None:
    """enrich_record must extract 'owner/repo' from html_url and pass it to classify_project_type.

    URL format: https://github.com/owner/repo/pull/N — segments at indices 3 and 4.

    Args: none

    Returns: None
    """
    record = _make_pr_record(html_url="https://github.com/pandas-dev/pandas/pull/99")
    with (
        patch("src.effects.agent.classifiers.classify_project_type", return_value="library") as mock_pt,
        patch("src.effects.agent.classifiers._classify_record_labels", return_value=("bug fix", "good", "other")),
    ):
        enrich_record(record=record)
    mock_pt.assert_called_once_with(repo_name="pandas-dev/pandas")


def test_enrich_record_with_none_html_url_does_not_crash() -> None:
    """enrich_record must not raise when html_url is None.

    Args: none

    Returns: None
    """
    record = _make_pr_record(html_url=None)
    with _mock_classifiers():
        result = enrich_record(record=record)
    assert isinstance(result, EnrichedPRComment)


def test_enrich_record_with_none_body_does_not_crash() -> None:
    """enrich_record must not raise when body is None.

    Args: none

    Returns: None
    """
    record = _make_pr_record(body=None)
    with _mock_classifiers():
        result = enrich_record(record=record)
    assert isinstance(result, EnrichedPRComment)


def test_disk_cache_hit_skips_llm_call(tmp_path) -> None:
    """_classify must return the disk-cached label without calling the agent when lru_cache is cold.

    Flow: first call populates both lru_cache and disk. After cache_clear(), the lru_cache
    is cold but the disk entry survives. The second call should read from disk and never
    reach agent.run().

    Args:
        tmp_path: isolated cache directory injected by pytest.

    Returns: None
    """
    classify_project_type.cache_clear()
    mock_agent = _make_mock_agent("application")

    with _llm_boundary(mock_agent, tmp_path):
        result_1 = classify_project_type(repo_name="owner/cached-repo")
        classify_project_type.cache_clear()
        result_2 = classify_project_type(repo_name="owner/cached-repo")

    assert result_1 == "application"
    assert result_2 == "application"
    assert mock_agent.run.call_count == 1
    classify_project_type.cache_clear()


def test_enrich_record_with_unparseable_url_forces_project_type_to_other() -> None:
    """enrich_record must set project_type to 'other' and skip classify_project_type
    when html_url has fewer than two path segments after stripping slashes.

    The URL 'https://example.com/single' yields one path segment, so owner is empty
    and the early-exit branch fires.

    Args: none

    Returns: None
    """
    enrich_record.cache_clear()
    record = _make_pr_record(html_url="https://example.com/single")
    with (
        patch("src.effects.agent.classifiers.classify_project_type") as mock_pt,
        patch("src.effects.agent.classifiers._classify_record_labels", return_value=("bug fix", "good", "other")),
    ):
        result = enrich_record(record=record)

    mock_pt.assert_not_called()
    assert result.project_type == "other"
    enrich_record.cache_clear()


def test_classify_with_retry_succeeds_on_first_attempt() -> None:
    """Returns correct label when first attempt succeeds — no retry.

    Args: none

    Returns: None
    """
    with patch("src.effects.agent.transport._get_agent") as mock_get_agent:
        mock_agent = MagicMock()
        mock_agent.run.return_value = MagicMock(content="library")
        mock_get_agent.return_value = mock_agent

        result = _classify_with_retry(
            prompt="classify repo",
            allowed=frozenset({"library", "tool"}),
            fallback="other",
        )

        assert result == "library"
        assert mock_agent.run.call_count == 1


def test_classify_with_retry_retries_on_exception_and_succeeds() -> None:
    """Retries after failure and returns label from the second attempt.

    Args: none

    Returns: None
    """
    with (
        patch("src.effects.agent.transport._get_agent") as mock_get_agent,
        patch("time.sleep"),
    ):
        mock_agent = MagicMock()
        mock_agent.run.side_effect = [Exception("rate limit"), MagicMock(content="tool")]
        mock_get_agent.return_value = mock_agent

        result = _classify_with_retry(
            prompt="classify repo",
            allowed=frozenset({"library", "tool"}),
            fallback="other",
        )

        assert result == "tool"
        assert mock_agent.run.call_count == 2


def test_classify_with_retry_returns_fallback_after_all_retries_exhausted() -> None:
    """Returns fallback only after max_retries consecutive failures.

    Args: none

    Returns: None
    """
    with (
        patch("src.effects.agent.transport._get_agent") as mock_get_agent,
        patch("time.sleep"),
    ):
        mock_agent = MagicMock()
        mock_agent.run.side_effect = Exception("rate limit")
        mock_get_agent.return_value = mock_agent

        result = _classify_with_retry(
            prompt="classify repo",
            allowed=frozenset({"library", "tool"}),
            fallback="other",
            max_retries=3,
        )

        assert result == "other"
        assert mock_agent.run.call_count == 3


def test_classify_with_retry_sleeps_with_exponential_backoff() -> None:
    """Sleep duration increases between retries.

    Args: none

    Returns: None
    """
    with (
        patch("src.effects.agent.transport._get_agent") as mock_get_agent,
        patch("time.sleep") as mock_sleep,
    ):
        mock_agent = MagicMock()
        mock_agent.run.side_effect = [
            Exception("err"),
            Exception("err"),
            MagicMock(content="library"),
        ]
        mock_get_agent.return_value = mock_agent

        _classify_with_retry(
            prompt="p",
            allowed=frozenset({"library"}),
            fallback="other",
            base_delay=1.0,
        )

        delays = [c.args[0] for c in mock_sleep.call_args_list]
        assert len(delays) == 2
        assert delays[1] > delays[0]


def test_enrich_record_memoization_via_classifier_cache(tmp_path) -> None:
    """Calling enrich_record twice with identical inputs must produce exactly 2 LLM calls, not 4.

    The first call makes one call for project_type and one unified call for the three
    record labels. The second call hits enrich_record's own lru_cache — zero additional
    LLM calls.

    Args: none

    Returns: None
    """
    enrich_record.cache_clear()
    classify_project_type.cache_clear()
    _classify_record_labels.cache_clear()

    _unified_json = '{"contribution_nature": "bug fix", "description_clarity": "good", "comment_type": "other"}'
    responses = [MagicMock(content="library"), MagicMock(content=_unified_json)]
    mock_agent = MagicMock()
    mock_agent.run.side_effect = responses
    record = _make_pr_record()

    with _llm_boundary(mock_agent, tmp_path):
        enrich_record(record=record)
        enrich_record(record=record)

    assert mock_agent.run.call_count == 2

    enrich_record.cache_clear()
    classify_project_type.cache_clear()
    _classify_record_labels.cache_clear()


def test_retry_seconds_from_text_parses_google_json() -> None:
    """Extracts retryDelay from Google's JSON error payload.

    Args: none

    Returns: None
    """
    payload = '{"error": {"details": [{"retryDelay": "17s"}]}}'
    assert _retry_seconds_from_text(payload) == 17.0


def test_retry_seconds_from_text_parses_groq_text() -> None:
    """Extracts the delay from Groq's free-text rate-limit message.

    Args: none

    Returns: None
    """
    message = "Rate limit reached for model. Please try again in 12.5s. Visit the docs."
    assert _retry_seconds_from_text(message) == 12.5


def test_retry_seconds_from_text_falls_back_when_unparseable() -> None:
    """Returns the fixed fallback delay when no value can be parsed.

    Args: none

    Returns: None
    """
    assert _retry_seconds_from_text("something unexpected") == 30.0


def test_call_agent_maps_provider_429_to_rate_limit() -> None:
    """A ModelProviderError with status 429 becomes a _RateLimitError carrying the delay.

    Args: none

    Returns: None
    """
    error = ModelProviderError(message="Please try again in 8s", status_code=429)
    with patch("src.effects.agent.transport._get_agent") as mock_get_agent:
        mock_get_agent.return_value.run.side_effect = error
        with pytest.raises(_RateLimitError) as exc_info:
            _call_agent(prompt="classify repo")

    assert exc_info.value.retry_seconds == 8.0


def test_call_agent_reraises_non_rate_limit_provider_error() -> None:
    """A ModelProviderError that is not a rate limit propagates unchanged.

    Args: none

    Returns: None
    """
    error = ModelProviderError(message="internal error", status_code=500)
    with patch("src.effects.agent.transport._get_agent") as mock_get_agent:
        mock_get_agent.return_value.run.side_effect = error
        with pytest.raises(ModelProviderError):
            _call_agent(prompt="classify repo")
