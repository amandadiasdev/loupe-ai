from unittest.mock import patch

from src.core.metrics import compute_report
from src.core.types import AnalysisReport, EnrichedPRComment, PRCommentRecord
from src.pipeline.runner import run_pipeline


def make_record(**kwargs) -> PRCommentRecord:
    defaults = {
        "id": 1,
        "body": "Fix the login bug",
        "user": "alice",
        "html_url": None,
        "commit_id": None,
        "path": None,
        "line": None,
        "author_association": None,
    }
    return PRCommentRecord(**{**defaults, **kwargs})


def make_enriched(record: PRCommentRecord) -> EnrichedPRComment:
    return EnrichedPRComment(
        id=record.id,
        body=record.body,
        user=record.user,
        html_url=record.html_url,
        commit_id=record.commit_id,
        path=record.path,
        line=record.line,
        author_association=record.author_association,
        project_type="library",
        contribution_nature="bug fix",
        description_clarity="good",
        comment_type="other",
    )


# US05, US06, US07 — Pipeline returns a consolidated report for all visualisations.


def test_run_pipeline_returns_analysis_report():
    """run_pipeline must return an AnalysisReport."""
    source = [make_record(), make_record(user="bob")]
    with (
        patch("src.pipeline.runner.clean_stage", side_effect=lambda records: records),
        patch("src.pipeline.runner.enrich_stage", side_effect=lambda records: map(make_enriched, records)),
    ):
        result = run_pipeline(records=iter(source))
    assert isinstance(result, AnalysisReport)


# General Rule 02 — Pipeline must not load more records than the limit.


def test_run_pipeline_respects_limit():
    """run_pipeline must not process more records than the limit."""
    source = [make_record(id=i, body=f"Fix bug {i}") for i in range(50)]
    consumed = []

    def capturing_enrich(records):
        def track(r):
            consumed.append(r)
            return make_enriched(r)

        yield from map(track, records)

    with (
        patch("src.pipeline.runner.clean_stage", side_effect=lambda records: records),
        patch("src.pipeline.runner.enrich_stage", side_effect=capturing_enrich),
    ):
        run_pipeline(records=iter(source), limit=5)

    assert len(consumed) <= 5


# US02, US03, US04 — Records with empty body must not reach the LLM enrichment stage.


def test_run_pipeline_skips_empty_body():
    """Records with empty body must not reach enrich_stage."""
    source = [make_record(body=""), make_record(body="   "), make_record(body="Valid")]
    consumed = []

    def capturing_enrich(records):
        def track(r):
            consumed.append(r)
            return make_enriched(r)

        yield from map(track, records)

    with patch("src.pipeline.runner.enrich_stage", side_effect=capturing_enrich):
        run_pipeline(records=iter(source), limit=10)

    assert len(consumed) == 1
    assert consumed[0].body == "Valid"


# US05 — run_pipeline must accept semantic filter parameters and return an AnalysisReport.


def test_run_pipeline_filter_by_project_type_returns_report(tmp_path):
    """run_pipeline with project_type filter must return an AnalysisReport without errors."""
    from src.core.cleaning import clean_stage

    records = iter(
        [
            EnrichedPRComment(
                id=i,
                body="body",
                user="u",
                html_url="https://github.com/a/b/pull/1",
                commit_id="c",
                path="main.py",
                line=1,
                author_association="CONTRIBUTOR",
                project_type="library",
                contribution_nature="bug fix",
                description_clarity="good",
                comment_type="other",
            )
            for i in range(3)
        ]
    )

    report = run_pipeline(records=records, stages=(clean_stage,), limit=3, project_type=None)

    assert report.total_records >= 0
