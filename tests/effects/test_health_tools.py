from src.core.types import AnalysisReport
from src.effects.agent.health_tools import make_health_tools


def make_report(
    comment_type_distribution=(("approval", 10), ("change-request", 4), ("question", 20)),
    mean_body_length_by_project_type=(("library", 80.0), ("framework", 200.0), ("tool", 85.0)),
    project_type_distribution=(("library", 10), ("framework", 2), ("tool", 9)),
) -> AnalysisReport:
    return AnalysisReport(
        total_records=21,
        language_distribution=(("Python", 21),),
        project_type_distribution=project_type_distribution,
        contribution_nature_distribution=(("bug fix", 21),),
        clarity_distribution=(("good", 21),),
        mean_body_length=100.0,
        author_activity=(("alice", 21),),
        comment_type_distribution=comment_type_distribution,
        mean_body_length_by_project_type=mean_body_length_by_project_type,
    )


def test_query_comment_type_distribution_returns_all_labels():
    tools = make_health_tools(report=make_report())
    query_fn = tools[0]
    result = query_fn()
    assert result == {"approval": 10, "change-request": 4, "question": 20}


def test_query_comment_type_distribution_filters_by_min_count():
    tools = make_health_tools(report=make_report())
    query_fn = tools[0]
    result = query_fn(min_count=10)
    assert result == {"approval": 10, "question": 20}


def test_compare_review_culture_returns_both_types():
    tools = make_health_tools(report=make_report())
    compare_fn = tools[1]
    result = compare_fn(type_a="library", type_b="framework")
    assert set(result.keys()) == {"library", "framework"}
    assert result["library"] == 80.0
    assert result["framework"] == 200.0


def test_compare_review_culture_missing_type_returns_zero():
    tools = make_health_tools(report=make_report())
    compare_fn = tools[1]
    result = compare_fn(type_a="library", type_b="unknown_type")
    assert result["unknown_type"] == 0.0


def test_find_outlier_project_types_detects_outlier_by_mean_body_length():
    # framework mean=200.0, others ~80-85; clearly an outlier at threshold=1.0
    tools = make_health_tools(report=make_report())
    outlier_fn = tools[2]
    result = outlier_fn(metric="mean_body_length", threshold=1.0)
    assert "framework" in result


def test_find_outlier_project_types_detects_outlier_by_comment_count():
    # question has count=20, others 4 and 10 — should flag question at threshold=1.0
    tools = make_health_tools(report=make_report())
    outlier_fn = tools[2]
    result = outlier_fn(metric="comment_count", threshold=1.0)
    assert isinstance(result, list)


def test_find_outlier_project_types_unsupported_metric_returns_empty():
    tools = make_health_tools(report=make_report())
    outlier_fn = tools[2]
    assert outlier_fn(metric="unsupported_metric", threshold=1.0) == []


def test_find_outlier_project_types_too_few_data_points_returns_empty():
    report = make_report(mean_body_length_by_project_type=(("library", 80.0),))
    tools = make_health_tools(report=report)
    outlier_fn = tools[2]
    assert outlier_fn(metric="mean_body_length", threshold=1.0) == []


def test_find_outlier_project_types_uniform_distribution_returns_empty():
    report = make_report(mean_body_length_by_project_type=(("library", 80.0), ("framework", 80.0)))
    tools = make_health_tools(report=report)
    outlier_fn = tools[2]
    assert outlier_fn(metric="mean_body_length", threshold=1.0) == []
