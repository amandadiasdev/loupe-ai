from src.core.types import AnalysisReport
from src.gui.results import extract_top, report_to_rows
from src.gui.filters import _none_if_all, _build_filter_params
from unittest.mock import patch, MagicMock


def make_report(**kwargs):
    defaults = {
        "total_records": 10,
        "language_distribution": (("py", 7), ("js", 3)),
        "project_type_distribution": (("library", 6), ("tool", 4)),
        "contribution_nature_distribution": (("bug fix", 5), ("feature", 5)),
        "clarity_distribution": (("clear", 6), ("partial", 3), ("unclear", 1)),
        "mean_body_length": 85.5,
        "author_activity": (("alice", 5), ("bob", 3)),
    }
    return AnalysisReport(**{**defaults, **kwargs})


def test_extract_top_returns_highest_count():
    report = make_report()
    assert extract_top(report.language_distribution) == "py"


def test_extract_top_empty_distribution_returns_na():
    assert extract_top(()) == "N/A"


def test_report_to_rows_contains_all_categories():
    rows = report_to_rows(report=make_report())
    categories = {r["category"] for r in rows}
    assert "language_distribution" in categories
    assert "project_type_distribution" in categories
    assert "contribution_nature_distribution" in categories
    assert "clarity_distribution" in categories


def test_report_to_rows_each_row_has_required_keys():
    rows = report_to_rows(report=make_report())
    assert all({"category", "value", "count"} <= r.keys() for r in rows)


def test_report_to_rows_counts_are_correct():
    rows = report_to_rows(report=make_report())
    py_row = next(r for r in rows if r["value"] == "py")
    assert py_row["count"] == 7


def test_none_if_all_returns_none_for_all():
    assert _none_if_all("All") is None


def test_none_if_all_returns_value_when_not_all():
    assert _none_if_all("library") == "library"


def test_none_if_all_returns_none_for_empty_string():
    assert _none_if_all("") is None


def test_build_filter_params_all_none_when_all_selected():
    params = _build_filter_params(
        project_type="All", contribution_nature="All", clarity="All", language="All", min_body_length=0
    )
    assert params == {
        "project_type": None,
        "contribution_nature": None,
        "clarity": None,
        "language": None,
        "min_body_length": 0,
    }


def test_build_filter_params_passes_specific_values():
    params = _build_filter_params(
        project_type="library", contribution_nature="bug fix", clarity="good", language="All", min_body_length=0
    )
    assert params["project_type"] == "library"
    assert params["contribution_nature"] == "bug fix"
    assert params["clarity"] == "good"


def test_build_filter_params_mixed_all_and_specific():
    params = _build_filter_params(
        project_type="All", contribution_nature="feature", clarity="All", language="All", min_body_length=0
    )
    assert params["project_type"] is None
    assert params["contribution_nature"] == "feature"
    assert params["clarity"] is None


def test_build_filter_params_includes_language_and_min_body():
    """_build_filter_params must accept and pass through language and min_body_length."""
    result = _build_filter_params(
        project_type="All",
        contribution_nature="bug fix",
        clarity="All",
        language="Python",
        min_body_length=50,
    )
    assert result["language"] == "Python"
    assert result["min_body_length"] == 50
    assert result["project_type"] is None
    assert result["contribution_nature"] == "bug fix"


def test_build_filter_params_language_all_returns_none():
    """language='All' must produce None in the result dict."""
    result = _build_filter_params(
        project_type="All",
        contribution_nature="All",
        clarity="All",
        language="All",
        min_body_length=0,
    )
    assert result["language"] is None


def test_build_filter_params_min_body_zero_preserved():
    """min_body_length=0 must be kept as 0, not converted to None."""
    result = _build_filter_params(
        project_type="All",
        contribution_nature="All",
        clarity="All",
        language="All",
        min_body_length=0,
    )
    assert result["min_body_length"] == 0


def test_render_filter_controls_returns_five_keys():
    """render_filter_controls must return a dict with exactly five keys."""
    from src.gui.app import render_filter_controls

    with (
        patch("streamlit.selectbox", return_value="All"),
        patch("streamlit.slider", return_value=0),
        patch("streamlit.subheader"),
        patch("streamlit.session_state", {}),
    ):
        result = render_filter_controls()

    assert set(result.keys()) == {"project_type", "contribution_nature", "clarity", "language", "min_body_length"}


def test_render_grouped_bar_skips_empty_data():
    """_render_grouped_bar must not call st.plotly_chart when data is an empty tuple."""
    from src.gui.charts import _render_grouped_bar

    with patch("src.gui.charts.st.plotly_chart") as mock_chart, patch("streamlit.subheader"):
        _render_grouped_bar(title="Clarity by Language", data=())

    mock_chart.assert_not_called()


def test_render_grouped_bar_calls_chart_with_non_empty_data():
    """_render_grouped_bar must call st.plotly_chart once when data is non-empty."""
    from src.gui.charts import _render_grouped_bar

    data = (("Python", (("good", 10), ("excellent", 5))),)

    with patch("src.gui.charts.st.plotly_chart") as mock_chart, patch("streamlit.subheader"):
        _render_grouped_bar(title="Clarity by Language", data=data)

    mock_chart.assert_called_once()
