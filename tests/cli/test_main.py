"""Tests for the 'analyze' subcommand in src/cli/__main__.py.

Verifies that the subcommand correctly orchestrates the full pipeline:
ingest → clean → enrich → display.

Patching strategy:
  Two real external boundaries are mocked: ingest_from_path (file I/O) and
  enrich_record (LLM API call). Everything else — clean_stage, hash_file,
  persistence — runs with real logic against a tmp_path so tests stay honest
  without hitting the network or leaving stale cache entries.
"""

import argparse
from unittest.mock import patch

from src.core.types import EnrichedPRComment, PRCommentRecord

from src.cli.__main__ import main, _validate_filters, _render_active_filters, _build_stages
from src.core.constants import PROJECT_TYPES, CONTRIBUTION_NATURES, CLARITY_LEVELS

_BASE_RECORD = PRCommentRecord(
    id=1,
    body="Fix the login bug so users can authenticate correctly",
    user="alice",
    html_url="https://github.com/owner/my-lib/pull/1",
    commit_id="abc123",
    path="src/auth.py",
    line=10,
    author_association="CONTRIBUTOR",
)

_ENRICHED_RECORD = EnrichedPRComment(
    id=1,
    body="Fix the login bug so users can authenticate correctly",
    user="alice",
    html_url="https://github.com/owner/my-lib/pull/1",
    commit_id="abc123",
    path="src/auth.py",
    line=10,
    author_association="CONTRIBUTOR",
    project_type="library",
    contribution_nature="bug fix",
    description_clarity="good",
    comment_type="other",
)


def test_analyze_calls_ingest_with_correct_path(tmp_path) -> None:
    """analyze must pass args.path to ingest_from_path as a keyword argument.

    Args: none

    Returns: None
    """
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    args = argparse.Namespace(command="analyze", path=str(dataset), limit=10)

    with (
        patch("src.cli.__main__.ingest_from_path", return_value=iter([_BASE_RECORD])) as mock_ingest,
        patch("src.pipeline.stages.enrich_record", return_value=_ENRICHED_RECORD),
        patch("src.cli.__main__._REPORT_CACHE_DIR", tmp_path / "analyzes"),
    ):
        main(args=args)

    mock_ingest.assert_called_once_with(path_str=str(dataset))


def test_analyze_limit_restricts_enrich_calls(tmp_path) -> None:
    """analyze must pass at most --limit records through enrich_stage.

    Even if ingest_from_path yields more, islice must cut the stream at limit.

    Args: none

    Returns: None
    """
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    args = argparse.Namespace(command="analyze", path=str(dataset), limit=1)

    with (
        patch("src.cli.__main__.ingest_from_path", return_value=iter([_BASE_RECORD, _BASE_RECORD, _BASE_RECORD])),
        patch("src.pipeline.stages.enrich_record", return_value=_ENRICHED_RECORD) as mock_enrich,
        patch("src.cli.__main__._REPORT_CACHE_DIR", tmp_path / "analyzes"),
        patch("src.pipeline.runner._REPORT_CACHE_DIR", tmp_path / "analyzes"),
    ):
        main(args=args)

    assert mock_enrich.call_count == 1


def test_analyze_skips_records_with_empty_body(tmp_path) -> None:
    """analyze must filter out records whose body is None or blank before enrichment.

    Args: none

    Returns: None
    """
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    args = argparse.Namespace(command="analyze", path=str(dataset), limit=10)

    empty_body = PRCommentRecord(
        id=2,
        body=None,
        user="bob",
        html_url="https://github.com/owner/repo/pull/2",
        commit_id="def",
        path="main.py",
        line=1,
        author_association="NONE",
    )

    with (
        patch("src.cli.__main__.ingest_from_path", return_value=iter([empty_body, _BASE_RECORD])),
        patch("src.pipeline.stages.enrich_record", return_value=_ENRICHED_RECORD) as mock_enrich,
        patch("src.cli.__main__._REPORT_CACHE_DIR", tmp_path / "analyzes"),
        patch("src.pipeline.runner._REPORT_CACHE_DIR", tmp_path / "analyzes"),
    ):
        main(args=args)

    assert mock_enrich.call_count == 1


def test_analyze_passes_filter_type_to_pipeline(tmp_path) -> None:
    """--filter-type deve ser repassado para run_pipeline como project_type."""
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    args = argparse.Namespace(
        command="analyze",
        path=str(dataset),
        limit=10,
        filter_type="library",
        filter_nature=None,
        filter_clarity=None,
        filter_language=None,
        min_body_length=0,
    )

    with (
        patch("src.cli.__main__.ingest_from_path", return_value=iter([_BASE_RECORD])),
        patch("src.pipeline.stages.enrich_record", return_value=_ENRICHED_RECORD),
        patch("src.cli.__main__._REPORT_CACHE_DIR", tmp_path / "analyzes"),
        patch("src.cli.__main__.run_pipeline") as mock_run,
    ):
        mock_run.return_value.__class__ = type("AnalysisReport", (), {})
        main(args=args)

    _, kwargs = mock_run.call_args
    assert kwargs.get("project_type") == "library"


def test_analyze_filter_flags_default_to_none(tmp_path) -> None:
    """Quando nenhum filtro é passado, run_pipeline recebe None em todos os campos semânticos."""
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    args = argparse.Namespace(
        command="analyze",
        path=str(dataset),
        limit=10,
        filter_type=None,
        filter_nature=None,
        filter_clarity=None,
        filter_language=None,
        min_body_length=0,
    )

    with (
        patch("src.cli.__main__.ingest_from_path", return_value=iter([_BASE_RECORD])),
        patch("src.pipeline.stages.enrich_record", return_value=_ENRICHED_RECORD),
        patch("src.cli.__main__._REPORT_CACHE_DIR", tmp_path / "analyzes"),
        patch("src.cli.__main__.run_pipeline") as mock_run,
    ):
        main(args=args)

    _, kwargs = mock_run.call_args
    assert kwargs.get("project_type") is None
    assert kwargs.get("contribution_nature") is None
    assert kwargs.get("clarity") is None


def test_build_stages_includes_filter_stage_when_language_set() -> None:
    """_build_stages deve incluir filter_stage no tuple quando language não é None."""
    from src.pipeline.stages import filter_stage, enrich_stage

    stages = _build_stages(language="python", min_body_length=10)
    names = [s.__name__ if hasattr(s, "__name__") else s.func.__name__ for s in stages]
    assert "filter_stage" in names


def test_build_stages_excludes_filter_stage_when_no_language() -> None:
    """_build_stages sem language retorna (clean_stage, enrich_stage)."""
    from src.pipeline.stages import enrich_stage

    stages = _build_stages(language=None, min_body_length=0)
    names = [s.__name__ if hasattr(s, "__name__") else s.func.__name__ for s in stages]
    assert "filter_stage" not in names


def test_validate_filters_no_warning_for_valid_values(capsys) -> None:
    args = argparse.Namespace(
        filter_type="library",
        filter_nature="bug fix",
        filter_clarity="good",
        filter_language=None,
    )
    _validate_filters(args=args)
    assert capsys.readouterr().err == ""


def test_validate_filters_warns_for_unknown_project_type(capsys) -> None:
    args = argparse.Namespace(
        filter_type="unknown_type",
        filter_nature=None,
        filter_clarity=None,
        filter_language=None,
    )
    _validate_filters(args=args)
    assert "unknown_type" in capsys.readouterr().err


def test_validate_filters_warns_for_unknown_clarity(capsys) -> None:
    args = argparse.Namespace(
        filter_type=None,
        filter_nature=None,
        filter_clarity="maybe",
        filter_language=None,
    )
    _validate_filters(args=args)
    assert "maybe" in capsys.readouterr().err


def test_render_active_filters_shows_active_filters() -> None:
    args = argparse.Namespace(
        filter_type="library",
        filter_nature=None,
        filter_clarity="good",
        filter_language="python",
    )
    _render_active_filters(args=args)  # não deve lançar


def test_render_active_filters_silent_when_no_filters() -> None:
    from unittest.mock import patch as mpatch

    args = argparse.Namespace(
        filter_type=None,
        filter_nature=None,
        filter_clarity=None,
        filter_language=None,
    )
    with mpatch("src.cli.__main__._err") as mock_err:
        _render_active_filters(args=args)
        mock_err.print.assert_not_called()


from src.core.types import AnalysisReport
from src.cli.__main__ import _render_summary


def _make_report_with_us07(**kwargs) -> AnalysisReport:
    defaults = {
        "total_records": 5,
        "language_distribution": (("Python", 5),),
        "project_type_distribution": (("library", 5),),
        "contribution_nature_distribution": (("bug fix", 5),),
        "clarity_distribution": (("good", 5),),
        "mean_body_length": 90.0,
        "author_activity": (("alice", 5),),
        "mean_body_length_by_language": (("Python", 90.0),),
        "clarity_by_language": (("Python", (("good", 5),)),),
    }
    defaults.update(kwargs)
    return AnalysisReport(**defaults)


def test_render_summary_includes_mean_body_length_by_language(capsys):
    """_render_summary prints a table for mean_body_length_by_language when non-empty."""
    report = _make_report_with_us07()
    _render_summary(report=report)
    captured = capsys.readouterr()
    assert "Mean Body Length by Language" in captured.out


def test_render_summary_omits_empty_mean_body_length_by_language(capsys):
    """_render_summary does not print a table for mean_body_length_by_language when empty."""
    report = _make_report_with_us07(mean_body_length_by_language=())
    _render_summary(report=report)
    captured = capsys.readouterr()
    assert "Mean Body Length by Language" not in captured.out


def test_render_summary_includes_clarity_by_language(capsys):
    """_render_summary prints a table for clarity_by_language when non-empty."""
    report = _make_report_with_us07()
    _render_summary(report=report)
    captured = capsys.readouterr()
    assert "Clarity by Language" in captured.out
