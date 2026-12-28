"""Integration tests for the core pipeline: clean_stage, compute_report, and filter_report — individually and combined."""

import dataclasses
from typing import Iterator

import pytest

from src.core.cleaning import clean_stage
from src.core.filters import filter_report
from src.core.metrics import compute_report
from src.core.types import EnrichedPRComment, PRCommentRecord


def _make_pr(body: str | None, path: str = "main.py") -> PRCommentRecord:
    return PRCommentRecord(
        id=1,
        body=body,
        user="alice",
        html_url="https://github.com/org/repo/pull/1",
        commit_id="abc",
        path=path,
        line=1,
        author_association="CONTRIBUTOR",
    )


def _enrich(pr: PRCommentRecord, **overrides) -> EnrichedPRComment:
    defaults = dict(
        project_type="library",
        contribution_nature="bug fix",
        description_clarity="good",
        comment_type="other",
    )
    return EnrichedPRComment(**{**dataclasses.asdict(pr), **defaults, **overrides})


# Scenario 1 — pipeline with mixed records (empty body + valid)


def test_clean_stage_drops_empty_bodies_before_compute_report():
    """clean_stage must remove records with empty/None body before compute_report."""
    raw = iter(
        [
            _make_pr(None),
            _make_pr(""),
            _make_pr("   "),
            _make_pr("fix login bug"),
            _make_pr("add tests"),
        ]
    )
    cleaned = clean_stage(records=raw)
    enriched = (_enrich(pr) for pr in cleaned)
    report = compute_report(records=enriched)
    assert report.total_records == 2


# Scenario 2 — filter_report chained after compute_report


def test_filter_report_by_project_type_after_compute_report():
    """filter_report must return only entries matching the given project_type."""
    records = iter(
        [
            _enrich(_make_pr("a"), project_type="library"),
            _enrich(_make_pr("b"), project_type="tool"),
            _enrich(_make_pr("c"), project_type="library"),
        ]
    )
    report = compute_report(records=records)
    filtered = filter_report(report=report, project_type="library")
    assert dict(filtered.project_type_distribution) == {"library": 2}


def test_filter_report_by_contribution_nature_after_compute_report():
    """filter_report by contribution_nature must exclude non-matching entries."""
    records = iter(
        [
            _enrich(_make_pr("a"), contribution_nature="bug fix"),
            _enrich(_make_pr("b"), contribution_nature="feature"),
        ]
    )
    report = compute_report(records=records)
    filtered = filter_report(report=report, contribution_nature="feature")
    assert dict(filtered.contribution_nature_distribution) == {"feature": 1}


def test_filter_report_by_clarity_after_compute_report():
    """filter_report by clarity must keep only matching clarity entries."""
    records = iter(
        [
            _enrich(_make_pr("a"), description_clarity="excellent"),
            _enrich(_make_pr("b"), description_clarity="basic"),
            _enrich(_make_pr("c"), description_clarity="excellent"),
        ]
    )
    report = compute_report(records=records)
    filtered = filter_report(report=report, clarity="excellent")
    assert dict(filtered.clarity_distribution) == {"excellent": 2}


# Scenario 3 — correct distributions: all pass vs. none pass


def test_filter_report_all_match_preserves_full_distribution():
    """filter_report with a filter that matches all records must not drop any entry."""
    records = iter(
        [
            _enrich(_make_pr("a"), project_type="framework"),
            _enrich(_make_pr("b"), project_type="framework"),
        ]
    )
    report = compute_report(records=records)
    filtered = filter_report(report=report, project_type="framework")
    assert dict(filtered.project_type_distribution) == {"framework": 2}


def test_filter_report_no_match_returns_empty_distribution():
    """filter_report with a filter that matches nothing must return an empty distribution tuple."""
    records = iter(
        [
            _enrich(_make_pr("a"), project_type="library"),
        ]
    )
    report = compute_report(records=records)
    filtered = filter_report(report=report, project_type="data")
    assert filtered.project_type_distribution == ()


# Scenario 4 — compute_report with empty stream


def test_filter_report_on_empty_report_returns_empty_distributions():
    """filter_report on a zeroed report must not raise and must return empty distributions."""
    report = compute_report(records=iter([]))
    filtered = filter_report(report=report, project_type="library")
    assert filtered.project_type_distribution == ()
    assert filtered.total_records == 0


# Scenario 5 — filter_report updates total_records to match the filtered subset


def test_filter_report_updates_total_records():
    """filter_report must set total_records to the count of the filtered subset, not the full dataset."""
    records = iter(
        [
            _enrich(_make_pr("a"), project_type="library"),
            _enrich(_make_pr("b"), project_type="tool"),
            _enrich(_make_pr("c"), project_type="library"),
        ]
    )
    report = compute_report(records=records)
    filtered = filter_report(report=report, project_type="library")
    assert filtered.total_records == 2  # 2 library records out of 3 total


# Scenario 6 — full chain: clean_stage → compute_report → filter_report


def test_full_pipeline_clean_compute_filter():
    """Full pipeline chain must propagate only cleaned records through compute_report into filter_report."""
    raw = iter(
        [
            _make_pr(None),
            _make_pr("fix bug"),
            _make_pr("add feature"),
        ]
    )
    cleaned = clean_stage(records=raw)
    enriched = (_enrich(pr) for pr in cleaned)
    report = compute_report(records=enriched)
    filtered = filter_report(report=report, project_type="library")
    assert filtered.total_records == 2
    assert dict(filtered.project_type_distribution) == {"library": 2}


# Scenario 7 — multiple simultaneous filters combine as intersection


def test_filter_report_multiple_filters_intersect():
    """filter_report with multiple filters must return the intersection, not independent marginals."""
    records = iter(
        [
            _enrich(_make_pr("a"), project_type="library", contribution_nature="bug fix"),
            _enrich(_make_pr("b"), project_type="library", contribution_nature="feature"),
            _enrich(_make_pr("c"), project_type="application", contribution_nature="bug fix"),
        ]
    )
    report = compute_report(records=records)
    filtered = filter_report(report=report, project_type="library", contribution_nature="bug fix")
    # Only record "a" is both library AND bug fix
    assert dict(filtered.project_type_distribution) == {"library": 1}
    assert dict(filtered.contribution_nature_distribution) == {"bug fix": 1}
    assert filtered.total_records == 1
