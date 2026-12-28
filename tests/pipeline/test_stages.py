from unittest.mock import patch

from src.core.types import EnrichedPRComment, PRCommentRecord
from src.pipeline.stages import enrich_stage, filter_stage

_ENRICHED_RECORD = EnrichedPRComment(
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


def make_record(body="Fix the login bug", path="main.py") -> PRCommentRecord:
    return PRCommentRecord(
        id=1,
        body=body,
        user="alice",
        html_url="https://github.com/owner/repo/pull/1",
        commit_id="abc",
        path=path,
        line=1,
        author_association="CONTRIBUTOR",
    )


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


def test_filter_stage_min_body_length_keeps_long_records():
    records = [make_record(body="short"), make_record(body="long enough body here")]
    result = list(filter_stage(records=iter(records), language=None, min_body_length=10))
    assert len(result) == 1
    assert result[0].body == "long enough body here"


def test_filter_stage_min_body_length_removes_short_records():
    records = [make_record(body="hi"), make_record(body="bye")]
    result = list(filter_stage(records=iter(records), language=None, min_body_length=5))
    assert result == []


def test_filter_stage_none_body_does_not_raise():
    records = [make_record(body=None), make_record(body="valid body text")]
    result = list(filter_stage(records=iter(records), language=None, min_body_length=1))
    assert len(result) == 1


def test_filter_stage_language_none_passes_all():
    records = [make_record(), make_record()]
    result = list(filter_stage(records=iter(records), language=None, min_body_length=1))
    assert len(result) == 2


def test_filter_stage_language_keeps_matching_extension():
    python_record = make_record(path="auth.py")
    go_record = make_record(path="main.go")
    records = [python_record, go_record]
    result = list(filter_stage(records=iter(records), language="Python", min_body_length=1))
    assert len(result) == 1
    assert result[0].path == "auth.py"


# US02, US03, US04 — Semantic enrichment via LLM (Groq)


def test_enrich_stage_returns_enriched_records():
    records = [make_record(), make_record()]
    with patch("src.pipeline.stages.enrich_record", side_effect=make_enriched):
        result = list(enrich_stage(records=iter(records)))
    assert len(result) == 2
    assert all(isinstance(r, EnrichedPRComment) for r in result)


def test_enrich_stage_is_lazy():
    call_count = {"n": 0}

    def counting_enrich(record):
        call_count["n"] += 1
        return make_enriched(record)

    records = [make_record(), make_record()]
    with patch("src.pipeline.stages.enrich_record", side_effect=counting_enrich):
        stage = enrich_stage(records=iter(records))
        assert call_count["n"] == 0
        next(stage)
        assert call_count["n"] == 1


# US05 — Post-LLM filtering by semantic labels


def test_enrich_filter_stage_filters_by_project_type():
    from src.pipeline.stages import enrich_filter_stage

    result = list(enrich_filter_stage(records=iter([_ENRICHED_RECORD]), project_type="library"))
    assert len(result) == 1


def test_enrich_filter_stage_excludes_non_matching():
    from src.pipeline.stages import enrich_filter_stage

    result = list(enrich_filter_stage(records=iter([_ENRICHED_RECORD]), project_type="framework"))
    assert result == []


def test_enrich_filter_stage_none_filter_passes_all():
    from src.pipeline.stages import enrich_filter_stage

    result = list(enrich_filter_stage(records=iter([_ENRICHED_RECORD, _ENRICHED_RECORD]), project_type=None))
    assert len(result) == 2


def test_enrich_filter_stage_filters_by_nature():
    from src.pipeline.stages import enrich_filter_stage

    result = list(enrich_filter_stage(records=iter([_ENRICHED_RECORD]), contribution_nature="feature"))
    assert result == []


def test_enrich_filter_stage_filters_by_clarity():
    from src.pipeline.stages import enrich_filter_stage

    result = list(enrich_filter_stage(records=iter([_ENRICHED_RECORD]), clarity="excellent"))
    assert result == []


from functools import partial
from src.pipeline.stages import filter_stage
from src.core.types import PRCommentRecord


def _make_record(body: str = "body text", path: str = "main.py") -> PRCommentRecord:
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


def test_filter_stage_language_none_passes_all():
    """filter_stage with language=None yields all records regardless of extension."""
    records = (_make_record(path="main.py"), _make_record(path="app.js"))
    result = list(filter_stage(records=iter(records), language=None, min_body_length=0))
    assert len(result) == 2


def test_filter_stage_language_keeps_matching_extension():
    """filter_stage with language='Python' keeps only .py records."""
    records = (_make_record(path="main.py"), _make_record(path="app.js"))
    result = list(filter_stage(records=iter(records), language="Python", min_body_length=0))
    assert len(result) == 1
    assert result[0].path == "main.py"


def test_filter_stage_min_body_length_drops_short_bodies():
    """filter_stage drops records whose body is shorter than min_body_length."""
    records = (_make_record(body="hi"), _make_record(body="this is a longer body text"))
    result = list(filter_stage(records=iter(records), language=None, min_body_length=10))
    assert len(result) == 1
    assert "longer" in result[0].body


def test_filter_stage_zero_min_body_keeps_all():
    """filter_stage with min_body_length=0 keeps all records regardless of body length."""
    records = (_make_record(body=""), _make_record(body="x"))
    result = list(filter_stage(records=iter(records), language=None, min_body_length=0))
    assert len(result) == 2


def test_filter_stage_returns_generator():
    """filter_stage must return a lazy generator, not a materialized collection."""
    import types

    records = (_make_record(),)
    result = filter_stage(records=iter(records), language=None, min_body_length=0)
    assert isinstance(result, types.GeneratorType)


def test_filter_stage_usable_via_partial():
    """filter_stage can be partially applied and passed as a pipeline stage callable."""
    stage = partial(filter_stage, language="Python", min_body_length=5)
    records = (_make_record(path="main.py", body="fix bug"), _make_record(path="app.js"))
    result = list(stage(records=iter(records)))
    assert len(result) == 1
    assert result[0].path == "main.py"
