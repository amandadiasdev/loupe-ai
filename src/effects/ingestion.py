"""
Data ingestion module for Pull Request datasets.

Lazy Evaluation Strategy:
This module employs a strict lazy evaluation strategy using the `ijson` library
and Python's `itertools`. Instead of parsing the entire JSON structure at once,
it reads the data stream and processes elements strictly on-demand.

Why Generators:
Generators (and functions like `yield from`, `map`, and `filter`) are used to
ensure that only a single PRCommentRecord is kept in memory at any given time
during iteration. This allows the system to process massive datasets (gigabytes
in size) without exhausting system RAM.

Handling Malformed Rows:
During the conversion from a raw dictionary to a PRCommentRecord, required fields
are validated. If a required field is missing, a ValueError is raised internally
with the row index. This error is immediately caught and mapped to `None`.
The pipeline then uses `filter(None, ...)` to silently skip these malformed rows,
ensuring the reader never crashes and yields only valid records.
"""

import logging

import ijson
import tempfile
import zipfile
import csv
from pathlib import Path
from itertools import chain
from typing import Iterator, Any, Optional
from src.core.types import PRCommentRecord, from_json_object, RepoData, IndexedItem, from_csv_row

logger = logging.getLogger(__name__)

DATASET_SLUG = "pelmers/github-public-pull-request-comments"
DATASET_FILE = "mined-comments-25stars-25prs-JavaScript.json/mined-comments-25stars-25prs-JavaScript.json"
DEFAULT_RAW_DIR = Path("data/raw")


def validate_field(field_name: str, value: Any, repo_name: str, idx: int) -> Any:
    """Validates that a required field is present and non-empty.

    Args:
        field_name (str): name of the field being validated.
        value (Any): value extracted from the dataset.
        repo_name (str): repository name, used for error context.
        idx (int): record index, used for error context.

    Returns:
        value (Any): the validated value, unchanged.

    Raises:
        ValueError: if value is None or an empty/whitespace-only string.
    """
    if value is None:
        raise ValueError(f"Missing required field '{field_name}' at repo '{repo_name}', index {idx}")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"Empty required field '{field_name}' at repo '{repo_name}', index {idx}")
    return value


def dict_to_record(item_tuple: IndexedItem, repo_name: str) -> Optional[PRCommentRecord]:
    """Converts a raw dictionary item into a PRCommentRecord.

    Validates required fields (id, body, user) with repo and index context,
    then delegates full parsing and normalization to from_json_object.

    Args:
        item_tuple (IndexedItem): a tuple of (index, raw dict) from enumerate().
        repo_name (str): repository name, used for error context.

    Returns:
        record (Optional[PRCommentRecord]): parsed record, or None if validation fails.
    """
    idx, data = item_tuple
    try:
        validate_field("id", data.get("id"), repo_name, idx)
        validate_field("body", data.get("body"), repo_name, idx)
        validate_field("user", data.get("user"), repo_name, idx)
        return from_json_object(data, repo_name=repo_name)
    except (ValueError, KeyError, TypeError) as exc:
        logger.debug("Skipping record at repo %r index %d: %s", repo_name, idx, exc)
        return None


def process_repo(repo_data: RepoData) -> Iterator[PRCommentRecord]:
    """Processes all PR comments for a single repository using pure functions.

    Args:
        repo_data (RepoData): a tuple of (repo_name, list of raw comment dicts).

    Returns:
        records (Iterator[PRCommentRecord]): valid records from the repository.
    """
    repo_name, comments = repo_data

    enumerated_comments = enumerate(comments)

    records_with_nones = map(lambda item: dict_to_record(item, repo_name), enumerated_comments)

    valid_records = filter(None, records_with_nones)

    return valid_records


def process_file(json_file_path: Path) -> Iterator[PRCommentRecord]:
    """
    Lazily reads a single JSON file and processes its repositories.

    The file handle stays open while the caller iterates — ijson reads
    from it on demand, so the with-block must not close before iteration
    ends. This is correct: the generator suspends inside the with-block
    until the next value is requested.

    Args:
        json_file_path: The Path object pointing to the JSON file.

    Yields:
        Valid PRCommentRecord instances extracted from the file.
    """
    with open(json_file_path, "rb") as f:
        repos_iterator = ((repo, tuple(items)) for repo, items in ijson.kvitems(f, ""))
        processed_repos = map(process_repo, repos_iterator)
        yield from chain.from_iterable(processed_repos)


def read_pull_requests(data_dir: Path) -> Iterator[PRCommentRecord]:
    """
    Main entry point for data ingestion. Reads all JSON files in a directory lazily.

    Args:
        data_dir: The Path object pointing to the directory containing dataset files.

    Yields:
        A continuous stream of PRCommentRecord instances across all JSON files.

    Raises:
        ValueError: if data_dir does not exist or is not a directory.
    """
    if not data_dir.exists():
        raise ValueError(f"Dataset path does not exist: {data_dir}")
    if not data_dir.is_dir():
        raise ValueError(f"Expected a directory, got a file: {data_dir}")

    json_files = data_dir.rglob("*.json")

    yield from chain.from_iterable(map(process_file, json_files))


def _find_downloaded_file(folder: Path) -> Path | None:
    """Returns the first .json file found in folder, or None.

    Args:
        folder (Path): directory to search for .json files.

    Returns:
        file_path (Path | None): path to the first .json file, or None if absent.
    """
    matches = tuple(filter(Path.is_file, folder.rglob("*.json")))
    return matches[0] if matches else None


def download_dataset(destination: Path = DEFAULT_RAW_DIR) -> Path:
    """Downloads the Kaggle PR dataset to disk if not already present.

    Skips the network call entirely if a .json file already exists in
    the destination folder — avoids re-downloading gigabytes on every run.

    Args:
        destination (Path): local folder where the dataset will be saved.

    Returns:
        dataset_path (Path): path to the .json file on disk.

    Raises:
        FileNotFoundError: if the download completes but no .json file is found.
    """
    destination.mkdir(parents=True, exist_ok=True)

    existing = _find_downloaded_file(destination)
    if existing:
        logger.debug("dataset already present at %s — skipping download", existing)
        return existing

    import kaggle  # lazy import — avoids auth at module load time

    logger.debug("downloading %s to %s", DATASET_SLUG, destination)
    kaggle.api.authenticate()
    if DATASET_FILE:
        kaggle.api.dataset_download_file(DATASET_SLUG, file_name=DATASET_FILE, path=str(destination))
        # Loop justified: side-effect I/O (extract + delete). Not a data transformation.
        for zip_path in destination.rglob("*.zip"):
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(zip_path.parent)
            zip_path.unlink()
    else:
        kaggle.api.dataset_download_files(DATASET_SLUG, path=str(destination), unzip=True)

    downloaded = _find_downloaded_file(destination)
    if not downloaded:
        raise FileNotFoundError(f"Download finished but no .json file found in {destination}")
    return downloaded


def _write_temp_file(data: bytes, suffix: str) -> Path:
    """Writes bytes to a named temporary file and returns its path.

    Args:
        data (bytes): raw content to write.
        suffix (str): file extension including the dot, e.g. '.json'.

    Returns:
        tmp_path (Path): path to the written temporary file.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        return Path(tmp.name)


def ingest_uploaded_file(data: bytes, filename: str) -> Iterator[PRCommentRecord]:
    """Saves uploaded bytes to a temporary file and ingests them as a stream of records.

    Args:
        data (bytes): Raw byte content of the file uploaded by the user.
        filename (str): Original filename, used to determine the file extension.

    Yields:
        PRCommentRecord: Valid records extracted from the file.
    """
    tmp_path = _write_temp_file(data=data, suffix=Path(filename).suffix)
    yield from process_file(tmp_path)


def ingest_from_path(path_str: str) -> Iterator[PRCommentRecord]:
    """Ingests records from a file path provided as a string.

    Dispatches to the CSV reader for .csv files and to the JSON reader otherwise.

    Args:
        path_str (str): Absolute or relative path to the JSON or CSV file.

    Yields:
        PRCommentRecord: Valid records extracted from the file.
    """
    path = Path(path_str)
    if path.suffix.lower() == ".csv":
        yield from read_pull_requests_from_csv(path)
    else:
        yield from process_file(path)


def read_pull_requests_from_csv(path: Path) -> Iterator[PRCommentRecord]:
    """Reads PRCommentRecord objects lazily from a CSV file, one row at a time.
    Uses csv.DictReader for lazy row-by-row parsing. Rows with missing or empty
    required fields are skipped with a logged warning — iteration never stops.
    File is opened with encoding='utf-8-sig' to handle Windows BOM.
    Does not use for as the main iteration mechanism — uses map() and filter().

    Args:
        path (Path): path to the CSV file.

    Yields:
        PRCommentRecord: one parsed record per valid CSV row.
    """

    def _parse_row(item: tuple[int, dict]) -> Optional[PRCommentRecord]:
        idx, row = item
        try:
            record = from_csv_row(row)
        except Exception as e:
            logger.warning("Skipping invalid CSV row at index %d: %s", idx, e)
            return None
        if record is None:
            logger.warning("Skipping invalid CSV row at index %d: missing or unparseable required fields", idx)
        return record

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        enumerated_rows = enumerate(reader, start=1)

        parsed_records = map(_parse_row, enumerated_rows)
        valid_records = filter(None, parsed_records)

        yield from valid_records
