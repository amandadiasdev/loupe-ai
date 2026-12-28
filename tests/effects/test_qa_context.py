from src.core.types import AnalysisReport
from src.effects.agent.qa_context import _fmt, _render_nested, _render_pairs, render_report_context


def make_report() -> AnalysisReport:
    return AnalysisReport(
        total_records=30,
        language_distribution=(("Python", 18), ("Go", 12)),
        project_type_distribution=(("library", 20), ("tool", 10)),
        contribution_nature_distribution=(("bug fix", 17), ("feature", 13)),
        clarity_distribution=(("good", 21), ("basic", 9)),
        mean_body_length=100.0,
        author_activity=(("alice", 19), ("bob", 11)),
        comment_type_distribution=(("approval", 12), ("question", 18)),
        mean_body_length_by_language=(("Python", 90.0), ("Go", 120.0)),
        mean_body_length_by_project_type=(("library", 80.0), ("tool", 140.0)),
        mean_body_length_by_nature=(("bug fix", 70.0), ("feature", 150.0)),
        mean_word_count=15.0,
        mean_word_count_by_language=(("Python", 14.0), ("Go", 18.0)),
        mean_word_count_by_project_type=(("library", 12.0), ("tool", 22.0)),
        mean_word_count_by_nature=(("bug fix", 11.0), ("feature", 21.0)),
        clarity_by_project_type=(("library", (("good", 15), ("basic", 5))), ("tool", (("good", 6), ("basic", 4)))),
        clarity_by_nature=(("bug fix", (("good", 10),)),),
    )


def test_fmt_int_renders_plain():
    assert _fmt(12) == "12"


def test_fmt_float_renders_two_decimals():
    assert _fmt(90.0) == "90.00"


def test_fmt_none_renders_na():
    assert _fmt(None) == "n/a"


def test_render_pairs_empty_returns_none():
    assert _render_pairs(()) == "none"


def test_render_pairs_renders_label_value_list():
    assert _render_pairs((("approval", 12), ("question", 18))) == "approval: 12, question: 18"


def test_render_nested_empty_returns_none():
    assert _render_nested(()) == "none"


def test_render_nested_renders_outer_and_inner():
    nested = (("library", (("good", 15), ("basic", 5))),)
    assert _render_nested(nested) == "library {good: 15, basic: 5}"


def test_render_report_context_includes_overview_values():
    context = render_report_context(report=make_report())
    assert "Total records: 30" in context
    assert "Mean body length: 100.00" in context
    assert "Mean word count: 15.00" in context


def test_render_report_context_includes_distribution_values():
    context = render_report_context(report=make_report())
    assert "Comment type: approval: 12, question: 18" in context


def test_render_report_context_includes_cross_breakdown():
    context = render_report_context(report=make_report())
    assert "library {good: 15, basic: 5}" in context


def test_render_report_context_renders_missing_data_as_none():
    context = render_report_context(report=make_report())
    # clarity_by_language was not provided, so its line must render as 'none'
    assert "Clarity by language: none" in context
