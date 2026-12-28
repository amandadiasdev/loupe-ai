from src.core.metrics import compute_report
from src.core.types import AnalysisReport, EnrichedPRComment
from unittest.mock import patch
from src.core.aggregation import mean_by_group, group_count_by


def make_enriched(
    body: str | None = "Fix bug",
    path: str | None = "main.py",
    user: str = "alice",
    project_type: str = "library",
    contribution_nature: str = "bug fix",
    description_clarity: str = "good",
    comment_type: str = "other",
    repo_name: str | None = None,
) -> EnrichedPRComment:
    return EnrichedPRComment(
        id=1,
        body=body,
        user=user,
        html_url="https://github.com/owner/repo/pull/1",
        commit_id="abc",
        path=path,
        line=1,
        author_association="CONTRIBUTOR",
        repo_name=repo_name,
        project_type=project_type,
        contribution_nature=contribution_nature,
        description_clarity=description_clarity,
        comment_type=comment_type,
    )


def test_compute_report_builds_per_language_sub_reports():
    records = [
        make_enriched(path="Main.java", user="alice", repo_name="a/java"),
        make_enriched(path="Util.java", user="alice", repo_name="a/java"),
        make_enriched(path="main.go", user="carol", repo_name="b/go"),
    ]
    result = compute_report(records=iter(records))
    by_language = dict(result.by_repo_language)
    assert set(by_language) == {"Java", "Go"}
    assert by_language["Java"].total_records == 2
    assert by_language["Go"].total_records == 1


def test_compute_report_doc_comment_inherits_repo_language():
    records = [
        make_enriched(path="Main.java", repo_name="a/java"),
        make_enriched(path="README.md", repo_name="a/java"),
    ]
    by_language = dict(compute_report(records=iter(records)).by_repo_language)
    assert set(by_language) == {"Java"}
    assert by_language["Java"].total_records == 2


def test_compute_report_top_author_differs_by_language():
    records = [
        make_enriched(path="Main.java", user="alice", repo_name="a/java"),
        make_enriched(path="Util.java", user="alice", repo_name="a/java"),
        make_enriched(path="main.go", user="carol", repo_name="b/go"),
    ]
    by_language = dict(compute_report(records=iter(records)).by_repo_language)
    assert max(by_language["Java"].author_activity, key=lambda entry: entry[1])[0] == "alice"
    assert max(by_language["Go"].author_activity, key=lambda entry: entry[1])[0] == "carol"


def test_compute_report_sub_reports_are_not_recursive():
    result = compute_report(records=iter([make_enriched(path="a.py", repo_name="r/py")]))
    python_report = dict(result.by_repo_language)["Python"]
    assert python_report.by_repo_language == ()


def test_compute_report_returns_analysis_report():
    result = compute_report(records=iter([make_enriched()]))
    assert isinstance(result, AnalysisReport)


def test_compute_report_counts_total_records():
    result = compute_report(records=iter([make_enriched(), make_enriched(), make_enriched()]))
    assert result.total_records == 3


def test_compute_report_language_from_path_extension():
    records = [make_enriched(path="auth.py"), make_enriched(path="app.js")]
    result = compute_report(records=iter(records))
    langs = dict(result.language_distribution)
    assert langs.get("Python") == 1
    assert langs.get("JavaScript") == 1


def test_compute_report_unknown_language_for_no_extension():
    result = compute_report(records=iter([make_enriched(path=None)]))
    langs = dict(result.language_distribution)
    assert langs.get("unknown") == 1


def test_compute_report_mean_body_length():
    records = [make_enriched(body="abc"), make_enriched(body="abcde")]
    result = compute_report(records=iter(records))
    assert result.mean_body_length == 4.0


def test_compute_report_empty_stream():
    result = compute_report(records=iter([]))
    assert result.total_records == 0
    assert result.mean_body_length is None


def test_compute_report_project_type_distribution():
    records = [
        make_enriched(project_type="library"),
        make_enriched(project_type="library"),
        make_enriched(project_type="tool"),
    ]
    result = compute_report(records=iter(records))
    dist = dict(result.project_type_distribution)
    assert dist.get("library") == 2
    assert dist.get("tool") == 1


def test_compute_report_contribution_nature_distribution():
    records = [
        make_enriched(contribution_nature="bug fix"),
        make_enriched(contribution_nature="feature"),
        make_enriched(contribution_nature="bug fix"),
    ]
    result = compute_report(records=iter(records))
    dist = dict(result.contribution_nature_distribution)
    assert dist.get("bug fix") == 2
    assert dist.get("feature") == 1


def test_compute_report_clarity_distribution():
    records = [
        make_enriched(description_clarity="good"),
        make_enriched(description_clarity="insufficient"),
        make_enriched(description_clarity="good"),
    ]
    result = compute_report(records=iter(records))
    dist = dict(result.clarity_distribution)
    assert dist.get("good") == 2
    assert dist.get("insufficient") == 1


def test_compute_report_author_activity():
    records = [
        make_enriched(user="alice"),
        make_enriched(user="bob"),
        make_enriched(user="alice"),
    ]
    result = compute_report(records=iter(records))
    activity = dict(result.author_activity)
    assert activity.get("alice") == 2
    assert activity.get("bob") == 1


# US06 — mean word count (global and stratified)


def test_compute_report_mean_word_count():
    records = [make_enriched(body="one two three"), make_enriched(body="four five")]
    result = compute_report(records=iter(records))
    assert result.mean_word_count == 2.5


def test_compute_report_mean_word_count_is_none_for_empty_stream():
    result = compute_report(records=iter([]))
    assert result.mean_word_count is None


def test_compute_report_mean_word_count_by_language():
    records = [make_enriched(body="one two three", path="main.py")]
    result = compute_report(records=iter(records))
    by_lang = dict(result.mean_word_count_by_language)
    assert by_lang.get("Python") == 3.0


def test_compute_report_mean_word_count_by_project_type():
    records = [make_enriched(body="one two", project_type="library")]
    result = compute_report(records=iter(records))
    by_type = dict(result.mean_word_count_by_project_type)
    assert by_type.get("library") == 2.0


def test_compute_report_mean_word_count_by_nature():
    records = [make_enriched(body="one two three", contribution_nature="bug fix")]
    result = compute_report(records=iter(records))
    by_nature = dict(result.mean_word_count_by_nature)
    assert by_nature.get("bug fix") == 3.0


# US06 — mean body length stratified


def test_compute_report_mean_body_length_by_language():
    records = [make_enriched(body="hello", path="main.py")]
    result = compute_report(records=iter(records))
    by_lang = dict(result.mean_body_length_by_language)
    assert by_lang.get("Python") == 5.0


def test_compute_report_mean_body_length_by_project_type():
    records = [make_enriched(body="hello", project_type="library")]
    result = compute_report(records=iter(records))
    by_type = dict(result.mean_body_length_by_project_type)
    assert by_type.get("library") == 5.0


def test_compute_report_mean_body_length_by_nature():
    records = [make_enriched(body="hello", contribution_nature="bug fix")]
    result = compute_report(records=iter(records))
    by_nature = dict(result.mean_body_length_by_nature)
    assert by_nature.get("bug fix") == 5.0


# US07 — clarity crossed with other dimensions


def test_compute_report_clarity_by_project_type():
    records = [make_enriched(project_type="library", description_clarity="good")]
    result = compute_report(records=iter(records))
    by_type = dict(result.clarity_by_project_type)
    assert dict(by_type["library"]).get("good") == 1


def test_compute_report_clarity_by_nature():
    records = [make_enriched(contribution_nature="bug fix", description_clarity="excellent")]
    result = compute_report(records=iter(records))
    by_nature = dict(result.clarity_by_nature)
    assert dict(by_nature["bug fix"]).get("excellent") == 1


def test_compute_report_clarity_by_language():
    records = [make_enriched(path="main.py", description_clarity="basic")]
    result = compute_report(records=iter(records))
    by_lang = dict(result.clarity_by_language)
    assert dict(by_lang["Python"]).get("basic") == 1


def test_compute_report_body_none_excluded_from_means():
    records = [make_enriched(body="hello"), make_enriched(body=None)]
    result = compute_report(records=iter(records))
    assert result.mean_body_length == 5.0
    assert result.mean_word_count == 1.0


def test_compute_report_unknown_language_for_unrecognized_extension():
    result = compute_report(records=iter([make_enriched(path="file.xyz")]))
    langs = dict(result.language_distribution)
    assert langs.get("unknown") == 1


def test_compute_report_delegates_mean_by_group_to_aggregation():
    with patch("src.core.metrics.mean_by_group", wraps=mean_by_group) as mock_mean:
        from src.core.metrics import compute_report

        compute_report(records=())
        assert mock_mean.called


def test_compute_report_delegates_group_count_by_to_aggregation():
    with patch("src.core.metrics.group_count_by", wraps=group_count_by) as mock_count:
        from src.core.metrics import compute_report

        compute_report(records=())
        assert mock_count.called
