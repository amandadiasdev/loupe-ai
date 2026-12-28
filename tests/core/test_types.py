import pytest

from src.core.constants import KNOWN_LANGUAGES
from src.core.types import (
    PRCommentRecord,
    EnrichedPRComment,
    from_csv_row,
    from_json_object,
)


def test_create_pull_request_record():
    """
    Ensure a PRCommentRecord can be instantiated with valid data and
    fields are accessible via dot notation.
    """
    pr = PRCommentRecord(
        id=1,
        body="test",
        user="user",
        html_url="url",
        commit_id="abc",
        path="file.py",
        line=10,
        author_association="CONTRIBUTOR",
    )

    assert pr.id == 1
    assert pr.body == "test"
    assert pr.user == "user"


def test_pull_request_record_is_immutable():
    """
    Verify that PRCommentRecord instances are immutable and raise
    AttributeError when attempting to modify a field.
    """
    pr = PRCommentRecord(1, None, None, None, None, None, None, None)

    with pytest.raises(AttributeError):
        pr.id = 2


def test_missing_required_field():
    """
    Confirm that missing required arguments during PRCommentRecord
    instantiation raises a TypeError.
    """
    with pytest.raises(TypeError):
        PRCommentRecord()


def test_enriched_record_inheritance():
    """
    Verify that EnrichedPRComment inherits from PRCommentRecord and
    allows direct access to parent fields (Polymorphism).
    """
    enriched = EnrichedPRComment(
        id=1,
        body="test body",
        user="octocat",
        html_url="http://url.com",
        commit_id="abc123",
        path="main.py",
        line=42,
        author_association="MEMBER",
        project_type="Library",
        contribution_nature="Fix",
        description_clarity="High",
        comment_type="other",
    )

    assert enriched.id == 1
    assert enriched.body == "test body"
    assert enriched.project_type == "Library"
    assert isinstance(enriched, PRCommentRecord)


def test_known_languages_is_immutable():
    """
    Ensure the KNOWN_LANGUAGES constant is a frozenset and does not
    allow adding new elements at runtime.
    """
    with pytest.raises(AttributeError):
        # frozenset does not have an .add() method
        KNOWN_LANGUAGES.add("Rust")


def test_from_csv_row_valid():
    """
    Test that from_csv_row correctly parses a valid dictionary and
    converts numeric strings to their appropriate types.
    """
    row = {"id": "1", "body": "text"}

    result = from_csv_row(row)

    assert result is not None
    assert result.id == 1
    assert result.body == "text"


def test_from_csv_row_missing_id():
    """
    Verify that from_csv_row returns None when the mandatory 'id'
    field is missing from the input dictionary.
    """
    row = {}

    result = from_csv_row(row)

    assert result is None


def test_from_csv_row_invalid_id():
    """
    Ensure from_csv_row returns None if the 'id' field cannot be
    cast to an integer.
    """
    row = {"id": "abc"}

    result = from_csv_row(row)

    assert result is None


def test_from_csv_row_empty_body():
    """
    Confirm that empty strings in the input dictionary are converted
    to None for nullable fields in the resulting record.
    """
    row = {"id": "1", "body": ""}

    result = from_csv_row(row)

    assert result.body is None


def test_from_json_object_valid():
    """
    Verify that from_json_object correctly builds a record from a
    dictionary representing a JSON object.
    """
    obj = {"id": 1, "body": "text"}

    result = from_json_object(obj)

    assert result is not None
    assert result.id == 1
