from src.core.filters import filter_by_project_type, filter_by_contribution_nature, filter_by_clarity
from src.core.types import EnrichedPRComment
from src.core.filters import filter_report
from src.core.types import AnalysisReport


def _make_record(**overrides) -> EnrichedPRComment:
    base = dict(
        id=1,
        body="body",
        user="user",
        html_url="https://github.com/a/b/pull/1",
        commit_id="abc",
        path="main.py",
        line=1,
        author_association="CONTRIBUTOR",
        project_type="library",
        contribution_nature="bug fix",
        description_clarity="good",
        comment_type="other",
    )
    base.update(overrides)
    return EnrichedPRComment(**base)


def _make_report(**kwargs) -> AnalysisReport:
    defaults = {
        "total_records": 10,
        "language_distribution": (("Python", 7), ("JavaScript", 3)),
        "project_type_distribution": (("library", 6), ("tool", 4)),
        "contribution_nature_distribution": (("bug fix", 5), ("feature", 5)),
        "clarity_distribution": (("good", 6), ("basic", 4)),
        "mean_body_length": 85.5,
        "author_activity": (("alice", 5), ("bob", 3)),
        # cross-tabs: library=6 (3 bug fix + 3 feature), tool=4 (2 bug fix + 2 feature)
        "contribution_nature_by_project_type": (
            ("library", (("bug fix", 3), ("feature", 3))),
            ("tool", (("bug fix", 2), ("feature", 2))),
        ),
        "project_type_by_contribution_nature": (
            ("bug fix", (("library", 3), ("tool", 2))),
            ("feature", (("library", 3), ("tool", 2))),
        ),
    }
    defaults.update(kwargs)
    return AnalysisReport(**defaults)


# US02 — filter_by_project_type must match, reject, or pass all when None.


def test_filter_by_project_type_match():
    assert filter_by_project_type(record=_make_record(), project_type="library") is True


def test_filter_by_project_type_no_match():
    assert filter_by_project_type(record=_make_record(), project_type="framework") is False


def test_filter_by_project_type_none_passes_all():
    assert filter_by_project_type(record=_make_record(), project_type=None) is True


# US03 — filter_by_contribution_nature must match, reject, or pass all when None.


def test_filter_by_contribution_nature_match():
    assert filter_by_contribution_nature(record=_make_record(), contribution_nature="bug fix") is True


def test_filter_by_contribution_nature_no_match():
    assert filter_by_contribution_nature(record=_make_record(), contribution_nature="feature") is False


def test_filter_by_contribution_nature_none_passes_all():
    assert filter_by_contribution_nature(record=_make_record(), contribution_nature=None) is True


# US04 — filter_by_clarity must match, reject, or pass all when None.


def test_filter_by_clarity_match():
    assert filter_by_clarity(record=_make_record(), clarity="good") is True


def test_filter_by_clarity_no_match():
    assert filter_by_clarity(record=_make_record(), clarity="excellent") is False


def test_filter_by_clarity_none_passes_all():
    assert filter_by_clarity(record=_make_record(), clarity=None) is True


# US08 — filter_report must narrow distributions by the requested criteria and preserve all untouched fields.


def test_filter_report_no_filters_returns_same_distributions():
    report = _make_report()
    result = filter_report(report)
    assert result.project_type_distribution == report.project_type_distribution
    assert result.contribution_nature_distribution == report.contribution_nature_distribution
    assert result.clarity_distribution == report.clarity_distribution


def test_filter_report_project_type_keeps_matching_entry():
    report = _make_report()
    result = filter_report(report, project_type="library")
    assert result.project_type_distribution == (("library", 6),)


def test_filter_report_project_type_removes_non_matching():
    report = _make_report()
    result = filter_report(report, project_type="framework")
    assert result.project_type_distribution == ()


def test_filter_report_contribution_nature_keeps_matching():
    report = _make_report()
    result = filter_report(report, contribution_nature="bug fix")
    assert result.contribution_nature_distribution == (("bug fix", 5),)


def test_filter_report_clarity_keeps_matching():
    report = _make_report()
    result = filter_report(report, clarity="good")
    assert result.clarity_distribution == (("good", 6),)


def test_filter_report_updates_total_records_and_preserves_mean():
    report = _make_report()
    result = filter_report(report, project_type="library")
    assert result.total_records == 6  # library count from project_type_distribution
    assert result.mean_body_length == report.mean_body_length


def test_filter_report_returns_frozen_dataclass():
    import dataclasses

    report = _make_report()
    result = filter_report(report, project_type="library")
    assert isinstance(result, AnalysisReport)
    try:
        result.total_records = 999
        assert False, "Should have raised FrozenInstanceError"
    except dataclasses.FrozenInstanceError:
        pass


def test_filter_report_combined_filters():
    report = _make_report()
    result = filter_report(report, project_type="library", contribution_nature="bug fix", clarity="good")
    # intersection: library has 3 bug fix records (from cross-tab)
    assert result.project_type_distribution == (("library", 3),)
    assert result.contribution_nature_distribution == (("bug fix", 3),)
    assert result.total_records == 3
    # clarity uses the marginal filtered by label (no triple cross-tab available)
    assert result.clarity_distribution == (("good", 6),)


def test_filter_report_preserves_language_and_author_distributions():
    report = _make_report()
    result = filter_report(report, project_type="library")
    assert result.language_distribution == report.language_distribution
    assert result.author_activity == report.author_activity


def test_filter_report_preserves_extended_fields():
    report = _make_report(
        mean_body_length_by_language=(("Python", 90.0),),
        clarity_by_project_type=(("library", (("good", 4),)),),
    )
    result = filter_report(report, project_type="library")
    assert result.mean_body_length_by_language == report.mean_body_length_by_language
    assert result.clarity_by_project_type == report.clarity_by_project_type


def test_filter_report_empty_distribution_stays_empty():
    report = _make_report(project_type_distribution=())
    result = filter_report(report, project_type="library")
    assert result.project_type_distribution == ()


# US08 — filters use exact equality; uppercase labels must not match.


def test_filter_by_project_type_case_sensitive():
    assert filter_by_project_type(record=_make_record(), project_type="Library") is False


def test_filter_by_contribution_nature_case_sensitive():
    assert filter_by_contribution_nature(record=_make_record(), contribution_nature="Bug Fix") is False


def test_filter_by_clarity_case_sensitive():
    assert filter_by_clarity(record=_make_record(), clarity="Good") is False


# US08 — language filtering selects the matching pre-computed sub-report.


def test_filter_report_language_selects_sub_report():
    java = _make_report(total_records=3, author_activity=(("alice", 3),))
    go = _make_report(total_records=2, author_activity=(("carol", 2),))
    report = _make_report(by_repo_language=(("Java", java), ("Go", go)))
    result = filter_report(report, language="Java")
    assert result.total_records == 3
    assert result.author_activity == (("alice", 3),)


def test_filter_report_unknown_language_returns_empty():
    report = _make_report(by_repo_language=(("Java", _make_report()),))
    result = filter_report(report, language="Rust")
    assert result.total_records == 0
    assert result.project_type_distribution == ()


def test_filter_report_language_then_marginal_filter():
    java = _make_report(project_type_distribution=(("library", 6), ("tool", 4)))
    report = _make_report(by_repo_language=(("Java", java),))
    result = filter_report(report, language="Java", project_type="library")
    assert result.project_type_distribution == (("library", 6),)
