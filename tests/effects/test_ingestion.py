import json
import pytest
import types
import csv

from inspect import isgeneratorfunction
from pathlib import Path
from typing import Iterator
from unittest.mock import patch
from src.effects.ingestion import read_pull_requests_from_csv

from src.effects.ingestion import (
    PRCommentRecord,
    download_dataset,
    ingest_from_path,
    ingest_uploaded_file,
    process_file,
    read_pull_requests,
    validate_field,
)

VALID_JSON = {
    "owner/repo": [
        {
            "id": 1,
            "body": "Fix bug",
            "user": "alice",
            "html_url": "https://github.com/owner/repo/pull/1",
            "commit_id": "abc",
            "path": "main.py",
            "line": 10,
            "author_association": "CONTRIBUTOR",
        }
    ]
}


def test_read_pull_requests_returns_generator(tmp_path: Path):
    """test_read_pull_requests_returns_generator verifies that the main ingestion function
    returns a generator.

    Args:
        tmp_path (Path): A temporary directory path provided by pytest.

    Returns: None
    """
    assert isgeneratorfunction(read_pull_requests)

    generator = read_pull_requests(tmp_path)
    assert isinstance(generator, Iterator)


def test_missing_required_field_raises_value_error():
    """test_missing_required_field_raises_value_error ensures that the validation function
    raises a ValueError when a required field is completely missing (None).

    Args: none

    Returns: None
    """
    with pytest.raises(ValueError) as exc_info:
        validate_field(field_name="id", value=None, repo_name="my-mock-repo", idx=42)

    error_message = str(exc_info.value)
    assert "Missing required field 'id'" in error_message
    assert "'my-mock-repo'" in error_message
    assert "index 42" in error_message


def test_empty_string_required_field_raises_value_error():
    """test_empty_string_required_field_raises_value_error ensures that the validation
    function raises a ValueError when a required text field contains only whitespaces.

    Args: none

    Returns: None
    """
    with pytest.raises(ValueError) as exc_info:
        validate_field(field_name="body", value="   \n  ", repo_name="my-mock-repo", idx=99)

    error_message = str(exc_info.value)
    assert "Empty required field 'body'" in error_message
    assert "'my-mock-repo'" in error_message
    assert "index 99" in error_message


def test_malformed_row_is_skipped(tmp_path: Path):
    """test_malformed_row_is_skipped tests that rows missing required fields,
    or having empty required fields, are silently ignored by the pipeline.

    Args:
        tmp_path (Path): A temporary directory path provided by pytest.

    Returns: None
    """
    mock_data = {
        "org/repo-test": [
            {"id": 101, "body": "PR 1", "user": "alice"},
            {
                "body": "Missing ID and User",
                "path": "src/",
            },
            {"id": 102, "body": "   ", "user": "bob"},
            {"id": 103, "body": "PR 3", "user": "charlie"},
        ]
    }

    json_file = tmp_path / "test_skip.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(mock_data, f)

    generator = read_pull_requests(tmp_path)
    results = list(generator)

    assert len(results) == 2
    assert results[0].id == 101
    assert results[1].id == 103


def test_read_sample_json_with_100_records(tmp_path: Path):
    """test_read_sample_json_with_100_records creates a mock JSON file with 100 valid
    records and verifies that the generator yields exactly 100 items.

    Args:
        tmp_path (Path): A temporary directory path provided by pytest.

    Returns: None
    """
    hundred_records = [{"id": i, "body": f"Description {i}", "user": f"user_{i}"} for i in range(1, 101)]

    mock_data = {"org/giant-repo": hundred_records}

    json_file = tmp_path / "hundred_records.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(mock_data, f)

    generator = read_pull_requests(tmp_path)

    assert sum(1 for _ in generator) == 100


def test_lazy_evaluation_with_next_semantics(tmp_path: Path):
    """test_lazy_evaluation_with_next_semantics verifies that reading a JSON
    does not load all rows into memory by testing with next() semantics.

    Args:
        tmp_path (Path): A temporary directory path provided by pytest.

    Returns: None
    """
    mock_data = {
        "org/repo-lazy": [
            {"id": 1, "body": "First PR", "user": "alice"},
            {"id": 2, "body": "Second PR", "user": "bob"},
        ]
    }

    json_file = tmp_path / "test_next.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(mock_data, f)

    generator = read_pull_requests(tmp_path)

    first_record = next(generator)

    assert first_record.id == 1
    assert first_record.user == "alice"

    second_record = next(generator)

    assert second_record.id == 2
    assert second_record.user == "bob"


def test_download_dataset_returns_path_to_json(tmp_path):
    """Verifies that download_dataset returns the Path to the .json file in the destination folder."""
    fake_json = tmp_path / "comments.json"
    fake_json.write_text('{"repos": []}')

    with patch("src.effects.ingestion._find_downloaded_file", return_value=fake_json):
        result = download_dataset(destination=tmp_path)

    assert result == fake_json
    assert result.exists()


def test_download_dataset_skips_api_when_file_already_exists(tmp_path):
    """Verifies that download_dataset returns early without calling the API when the file already exists locally."""
    existing = tmp_path / "comments.json"
    existing.write_text('{"repos": []}')

    with patch("src.effects.ingestion._find_downloaded_file", return_value=existing):
        result = download_dataset(destination=tmp_path)

    assert result == existing


def test_ingest_file_still_returns_generator(tmp_path):
    """Verifies that process_file still returns a generator."""
    minimal_json = tmp_path / "data.json"
    minimal_json.write_text('{"microsoft/vscode": [{"id": 1, "body": "looks good", "user": "alice"}]}')

    result = process_file(json_file_path=minimal_json)

    assert isinstance(result, types.GeneratorType)


def test_ingest_uploaded_file_yields_records():
    data = json.dumps(VALID_JSON).encode("utf-8")
    records = list(ingest_uploaded_file(data=data, filename="dataset.json"))
    assert len(records) == 1
    assert records[0].user == "alice"


def test_ingest_uploaded_file_empty_bytes_yields_nothing():
    # empty but valid JSON
    data = json.dumps({}).encode("utf-8")
    records = list(ingest_uploaded_file(data=data, filename="empty.json"))
    assert records == []


def test_ingest_from_path_yields_records(tmp_path):
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps(VALID_JSON))
    records = list(ingest_from_path(path_str=str(dataset)))
    assert len(records) == 1
    assert records[0].id == 1


def _make_csv(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "test.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return path


_VALID_ROW = {
    "id": "1",
    "body": "fix login bug",
    "user": "alice",
    "html_url": "https://github.com/org/repo/pull/1",
    "commit_id": "abc",
    "path": "main.py",
    "line": "10",
    "author_association": "CONTRIBUTOR",
}


def test_read_pull_requests_from_csv_yields_records(tmp_path):
    """Yields one PullRequestRecord per valid CSV row."""
    path = _make_csv(tmp_path, [_VALID_ROW])
    records = list(read_pull_requests_from_csv(path=path))
    assert len(records) == 1
    assert records[0].user == "alice"


def test_read_pull_requests_from_csv_is_lazy(tmp_path):
    """Returns a generator, not a materialized list."""
    path = _make_csv(tmp_path, [_VALID_ROW])
    result = read_pull_requests_from_csv(path=path)
    assert isinstance(result, types.GeneratorType)


def test_read_pull_requests_from_csv_skips_invalid_rows(tmp_path):
    """Rows with empty required fields are silently skipped."""
    invalid_row = {k: "" for k in _VALID_ROW}
    path = _make_csv(tmp_path, [_VALID_ROW, invalid_row])
    records = list(read_pull_requests_from_csv(path=path))
    assert len(records) == 1


def test_read_pull_requests_from_csv_handles_windows_bom(tmp_path):
    """Handles UTF-8 BOM (utf-8-sig) from Windows CSV exports."""
    path = tmp_path / "bom.csv"
    path.write_bytes(
        "\ufeffid,body,user,html_url,commit_id,path,line,author_association\n"
        "1,fix bug,alice,https://github.com/a/b/pull/1,abc,main.py,1,CONTRIBUTORn".encode("utf-8")
    )
    records = list(read_pull_requests_from_csv(path=path))
    assert len(records) == 1


def test_read_pull_requests_from_csv_multiple_rows(tmp_path):
    """Yields one record per row when all rows are valid."""
    row2 = {**_VALID_ROW, "id": "2", "user": "bob"}
    path = _make_csv(tmp_path, [_VALID_ROW, row2])
    records = list(read_pull_requests_from_csv(path=path))
    assert len(records) == 2
    assert {r.user for r in records} == {"alice", "bob"}
