import types

from src.core.cleaning import clean_stage
from src.core.types import PRCommentRecord


def make_record(body: str | None) -> PRCommentRecord:
    return PRCommentRecord(
        id=1,
        body=body,
        user="alice",
        html_url=None,
        commit_id=None,
        path="main.py",
        line=None,
        author_association=None,
    )


def test_clean_stage_removes_none_body():
    records = [make_record(None), make_record("Valid description")]
    result = list(clean_stage(records=iter(records)))
    assert len(result) == 1


def test_clean_stage_removes_empty_string():
    records = [make_record(""), make_record("Fix bug")]
    result = list(clean_stage(records=iter(records)))
    assert len(result) == 1


def test_clean_stage_removes_whitespace_only():
    records = [make_record("   "), make_record("Add feature")]
    result = list(clean_stage(records=iter(records)))
    assert len(result) == 1


def test_clean_stage_keeps_valid_records():
    records = [make_record("Fix login"), make_record("Add dark mode")]
    result = list(clean_stage(records=iter(records)))
    assert len(result) == 2


def test_clean_stage_returns_iterator():
    result = clean_stage(records=iter([]))
    assert hasattr(result, "__iter__")
