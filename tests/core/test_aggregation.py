import pytest
from src.core.aggregation import count_records, sum_by, mean_by, group_count
from src.core.types import PRCommentRecord


def make_pr(user=None, line=0):
    return PRCommentRecord(
        id=1,
        body=None,
        user=user,
        html_url=None,
        commit_id=None,
        path=None,
        line=line,
        author_association=None,
    )


def test_count_records_basic():
    """Counts correctly when there is more than one record."""
    records = [make_pr("ana"), make_pr("bob")]
    assert count_records(records) == 2


def test_count_records_empty():
    """Empty list should return 0."""
    assert count_records([]) == 0


def test_sum_by():
    """Sums line values from multiple records."""
    records = [make_pr("ana", 10), make_pr("bob", 5)]
    total = sum_by(records, lambda r: r.line)
    assert total == 15


def test_sum_by_empty():
    """No records means the sum is 0.0."""
    assert sum_by([], lambda r: r.line) == 0.0


def test_mean_by():
    """Calculates the average correctly."""
    records = [make_pr("ana", 10), make_pr("bob", 6)]
    result = mean_by(records, lambda r: r.line)
    assert result == 8


def test_mean_by_empty():
    """Empty input returns None instead of raising an error."""
    assert mean_by([], lambda r: r.line) is None


def test_group_count_basic():
    """Groups by user and counts occurrences."""
    records = [make_pr("ana"), make_pr("ana"), make_pr("bob")]
    result = group_count(records, lambda r: r.user)

    assert ("ana", 2) in result
    assert ("bob", 1) in result


def test_group_count_with_none():
    """None users should appear as 'unknown'."""
    records = [make_pr(None), make_pr("ana")]
    result = group_count(records, lambda r: r.user)

    assert ("unknown", 1) in result
    assert ("ana", 1) in result


def test_group_count_sorted():
    """Result should be sorted by key."""
    records = [make_pr("zara"), make_pr("ana"), make_pr("bob")]
    result = group_count(records, lambda r: r.user)

    assert result == (("ana", 1), ("bob", 1), ("zara", 1))
