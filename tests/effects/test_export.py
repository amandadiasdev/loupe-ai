import csv, io, json
from src.effects.export import to_csv, to_json
from src.core.types import AnalysisReport
from src.effects.export import (
    _active_filter_summary,
    _dominant_entry,
    _markdown_to_pdf_markup,
    nested_dist_to_rows,
    to_markdown,
    to_pdf,
)


def make_report(**kwargs):
    defaults = {
        "total_records": 10,
        "language_distribution": (("py", 7), ("js", 3)),
        "project_type_distribution": (("library", 6), ("tool", 4)),
        "contribution_nature_distribution": (("bug fix", 5), ("feature", 5)),
        "clarity_distribution": (("excellent", 3), ("good", 3), ("basic", 3), ("insufficient", 1)),
        "mean_body_length": 85.5,
        "author_activity": (("alice", 5), ("bob", 3)),
    }
    return AnalysisReport(**{**defaults, **kwargs})


def test_to_csv_has_header():
    output = to_csv(report=make_report())
    assert output.startswith("category,value,count")


def test_to_csv_contains_language_rows():
    output = to_csv(report=make_report())
    assert "language_distribution,py,7" in output


def test_to_json_is_valid_json():
    output = to_json(report=make_report())
    parsed = json.loads(output)
    assert parsed["total_records"] == 10


def test_to_json_contains_distributions():
    output = to_json(report=make_report())
    parsed = json.loads(output)
    assert "language_distribution" in parsed


def test_nested_dist_to_rows_single_group():
    nested = (("library", (("good", 3), ("basic", 1))),)
    assert nested_dist_to_rows(nested) == (("library", "good", 3), ("library", "basic", 1))


def test_nested_dist_to_rows_multiple_groups():
    nested = (("library", (("good", 2),)), ("tool", (("basic", 1), ("excellent", 4))))
    result = nested_dist_to_rows(nested)
    assert ("library", "good", 2) in result
    assert ("tool", "excellent", 4) in result


def test_nested_dist_to_rows_returns_tuple():
    assert isinstance(nested_dist_to_rows((("library", (("good", 1),)),)), tuple)


def test_nested_dist_to_rows_empty_input():
    assert nested_dist_to_rows(()) == ()


def test_nested_dist_to_rows_preserves_order():
    nested = (("library", (("good", 3), ("basic", 1), ("insufficient", 0))),)
    result = nested_dist_to_rows(nested)
    assert result[0][1] == "good"
    assert result[1][1] == "basic"
    assert result[2][1] == "insufficient"


def test_to_markdown_returns_string():
    assert isinstance(to_markdown(report=make_report()), str)


def test_to_markdown_contains_total_records():
    assert "10" in to_markdown(report=make_report())


def test_to_markdown_contains_all_distribution_headers():
    result = to_markdown(report=make_report())

    for dist_header in (
        "Language Distribution",
        "Project Type Distribution",
        "Contribution Nature Distribution",
        "Clarity Distribution",
    ):
        assert dist_header in result


def test_to_markdown_contains_table_syntax():
    assert " |" in to_markdown(report=make_report())


def test_to_markdown_contains_us06_fields():
    report = make_report(
        mean_body_length_by_language=(("python", 42.0),),
        mean_word_count=7.5,
        mean_word_count_by_language=(("python", 6.0),),
    )
    result = to_markdown(report=report)
    assert "python" in result


def test_to_markdown_contains_us07_fields():
    report = make_report(clarity_by_project_type=(("library", (("good", 3),)),))
    result = to_markdown(report=report)
    assert "library" in result


def test_to_csv_includes_mean_body_length_by_language():
    report = make_report(mean_body_length_by_language=(("python", 42.0), ("javascript", 18.0)))
    result = to_csv(report=report)
    assert "mean_body_length_by_language" in result


def test_to_csv_includes_clarity_by_project_type():
    report = make_report(clarity_by_project_type=(("library", (("good", 3),)),))
    result = to_csv(report=report)
    assert "clarity_by_project_type" in result


def test_to_json_includes_all_new_fields():
    import json

    report = make_report(
        mean_body_length_by_language=(("python", 42.0),),
        mean_word_count=7.5,
        clarity_by_project_type=(("library", (("good", 3),)),),
    )
    data = json.loads(to_json(report=report))
    assert "mean_body_length_by_language" in data
    assert "mean_word_count" in data
    assert "clarity_by_project_type" in data


def test_to_markdown_includes_mean_body_length_by_language():
    """to_markdown includes the mean_body_length_by_language section when non-empty."""
    report = make_report(mean_body_length_by_language=(("Python", 120.5), ("JavaScript", 80.0)))
    output = to_markdown(report=report)
    assert "Mean Body Length by Language" in output
    assert "Python" in output


def test_to_markdown_omits_empty_us07_sections():
    """to_markdown omits sections for empty tuple fields."""
    report = make_report(mean_body_length_by_language=())
    output = to_markdown(report=report)
    assert "Mean Body Length by Language" not in output


def test_to_markdown_includes_clarity_by_language():
    """to_markdown includes clarity_by_language as a nested table when non-empty."""
    report = make_report(clarity_by_language=(("Python", (("good", 5), ("basic", 2))),))
    output = to_markdown(report=report)
    assert "Clarity Distribution by Language" in output
    assert "Python" in output


def test_markdown_to_pdf_markup_converts_bold():
    assert _markdown_to_pdf_markup("a **bold** word") == "a <b>bold</b> word"


def test_markdown_to_pdf_markup_escapes_xml_chars():
    result = _markdown_to_pdf_markup("a < b & c > d")
    assert "&lt;" in result and "&amp;" in result and "&gt;" in result


def test_dominant_entry_returns_top_label_and_share():
    label, share = _dominant_entry((("approval", 10), ("question", 30)))
    assert label == "question"
    assert round(share) == 75


def test_dominant_entry_empty_returns_none():
    assert _dominant_entry(()) is None


def test_active_filter_summary_names_active_filters():
    summary = _active_filter_summary(active_filters={"project_type": "library", "contribution_nature": None})
    assert "project type" in summary
    assert "library" in summary
    assert "contribution nature" not in summary


def test_active_filter_summary_no_filters():
    summary = _active_filter_summary(
        active_filters={"project_type": "All", "contribution_nature": None, "min_body_length": 0}
    )
    assert "No filters applied" in summary


def test_to_pdf_returns_valid_pdf_bytes():
    result = to_pdf(report=make_report())
    assert isinstance(result, bytes)
    assert result.startswith(b"%PDF")


def test_to_pdf_with_narrative_and_filters_returns_valid_pdf():
    result = to_pdf(
        report=make_report(comment_type_distribution=(("approval", 6), ("question", 4))),
        narrative="The review culture is **healthy**.\n\nMost comments are approvals.",
        active_filters={"project_type": "library", "min_body_length": 0},
    )
    assert isinstance(result, bytes)
    assert result.startswith(b"%PDF")
