"""
Core type definitions for the pull request analysis pipeline.

Problem
-------
The system processes a large dataset of GitHub pull request comments. To ensure
consistency across all pipeline stages, we define a shared, immutable type system
to represent pull request data.

Approach
--------
We use frozen dataclasses to model immutable records, ensuring transformations
remain functional and side-effect free throughout the pipeline.

Factory functions defined in this module are responsible for safely constructing
records from raw external data sources such as CSV rows and JSON objects.

Design Decisions
----------------
- frozen dataclasses are used to guarantee immutability while supporting inheritance.
- Optional fields allow handling incomplete or missing dataset values safely.
- Type aliases (PRCommentStream, EnrichedPRCommentStream) improve readability of pipeline signatures.
- EnrichedPRComment inherits from PRCommentRecord to support polymorphism across
  filters, aggregations, and enrichment stages.
- Parsing and normalization logic is centralized through a shared helper function
  to reduce duplication between CSV and JSON factories.

Public Exports
--------------
- PRCommentRecord
- EnrichedPRComment
- PRCommentStream
- EnrichedPRCommentStream
- RepoData
- IndexedItem
- from_json_object
- from_csv_row
- AnalysisReport
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, Iterator, Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PRCommentRecord:
    id: int
    body: Optional[str]
    user: Optional[str]
    html_url: Optional[str]
    commit_id: Optional[str]
    path: Optional[str]
    line: Optional[int]
    author_association: Optional[str]
    repo_name: Optional[str] = None
    diff_hunk: Optional[str] = None


@dataclass(frozen=True, kw_only=True)
class EnrichedPRComment(PRCommentRecord):
    project_type: str
    contribution_nature: str
    description_clarity: str
    comment_type: str


PRCommentStream = Iterator[PRCommentRecord]
EnrichedPRCommentStream = Iterator[EnrichedPRComment]
RepoData = tuple[str, tuple[Any, ...]]
IndexedItem = tuple[int, dict[str, Any]]


def _create_record(data: dict[str, Any], repo_name: Optional[str] = None) -> Optional[PRCommentRecord]:
    """Centralized logic to instantiate a PRCommentRecord from raw data.

    Handles type conversion and normalization of empty or missing values.
    Returns None when mandatory fields are absent or unparseable.

    Args:
        data (dict[str, Any]): raw key-value mapping from a JSON object or CSV row.
        repo_name (Optional[str]): repository name to attach to the record.

    Returns:
        record (Optional[PRCommentRecord]): parsed record, or None if invalid.
    """
    try:
        pr_id = int(data["id"])

        def clean(key: str) -> Optional[str]:
            val = data.get(key)
            return None if val is None else (str(val).strip() or None)

        line_raw = data.get("line")
        line_str = str(line_raw).strip() if line_raw is not None else ""
        line = int(line_str) if line_str else None

        return PRCommentRecord(
            id=pr_id,
            body=clean("body"),
            user=clean("user"),
            html_url=clean("html_url"),
            commit_id=clean("commit_id"),
            path=clean("path"),
            line=line,
            author_association=clean("author_association"),
            repo_name=repo_name,
            diff_hunk=clean("diff_hunk"),
        )
    except (KeyError, ValueError, TypeError) as exc:
        logger.debug(
            "Could not parse record from raw data: %s — data keys: %s",
            exc,
            tuple(data.keys()) if isinstance(data, dict) else type(data),
        )
        return None


def from_json_object(obj: dict[str, Any], repo_name: Optional[str] = None) -> Optional[PRCommentRecord]:
    """Constructs a PRCommentRecord from a raw JSON object.

    Thin wrapper around _create_record. Use this outside the ingestion pipeline
    (e.g. tests, one-off parsing). For pipeline use, prefer dict_to_record in
    effects/ingestion.py — it adds per-field validation with repo and index context.

    Args:
        obj (dict[str, Any]): raw dictionary from a JSON source.
        repo_name (Optional[str]): optional repository name to attach to the record.

    Returns:
        record (Optional[PRCommentRecord]): parsed record, or None if invalid.
    """
    return _create_record(obj, repo_name=repo_name)


def from_csv_row(row: dict[str, str], repo_name: Optional[str] = None) -> Optional[PRCommentRecord]:
    """Constructs a PRCommentRecord from a CSV row dictionary.

    Args:
        row (dict[str, str]): raw dictionary from a CSV reader.
        repo_name (Optional[str]): optional repository name to attach to the record.

    Returns:
        record (Optional[PRCommentRecord]): parsed record, or None if invalid.
    """
    return _create_record(row, repo_name=repo_name)


type Distribution = tuple[tuple[str, int], ...]
type MeanByGroup = tuple[tuple[str, float], ...]
type NestedDist = tuple[tuple[str, Distribution], ...]


@dataclass(frozen=True)
class AnalysisReport:
    total_records: int
    language_distribution: Distribution
    project_type_distribution: Distribution
    contribution_nature_distribution: Distribution
    clarity_distribution: Distribution
    mean_body_length: Optional[float]
    author_activity: Distribution
    comment_type_distribution: Distribution = field(default_factory=tuple)
    mean_body_length_by_language: MeanByGroup = field(default_factory=tuple)
    mean_body_length_by_project_type: MeanByGroup = field(default_factory=tuple)
    mean_body_length_by_nature: MeanByGroup = field(default_factory=tuple)
    mean_word_count: Optional[float] = None
    mean_word_count_by_language: MeanByGroup = field(default_factory=tuple)
    mean_word_count_by_project_type: MeanByGroup = field(default_factory=tuple)
    mean_word_count_by_nature: MeanByGroup = field(default_factory=tuple)
    clarity_by_project_type: NestedDist = field(default_factory=tuple)
    clarity_by_nature: NestedDist = field(default_factory=tuple)
    clarity_by_language: NestedDist = field(default_factory=tuple)
    project_type_by_language: NestedDist = field(default_factory=tuple)
    contribution_nature_by_language: NestedDist = field(default_factory=tuple)
    contribution_nature_by_project_type: NestedDist = field(default_factory=tuple)
    project_type_by_contribution_nature: NestedDist = field(default_factory=tuple)
    total_body_length_by_language: MeanByGroup = field(default_factory=tuple)
    total_word_count_by_language: MeanByGroup = field(default_factory=tuple)
    by_repo_language: tuple[tuple[str, "AnalysisReport"], ...] = field(default_factory=tuple)
