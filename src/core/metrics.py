"""
Aggregation entry point: consumes an EnrichedPRCommentStream and produces an AnalysisReport.

Problem
-------
The pipeline yields EnrichedPRComment one at a time, but multiple aggregations are
needed over the same data (counts, means, group distributions).

Approach
--------
Materialize the stream into a tuple once, then pass it independently to each
aggregation function from core.aggregation.
"""

import dataclasses
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Optional
from urllib.parse import urlparse

from src.core.aggregation import (
    count_records,
    group_count,
    group_count_by,
    mean_by,
    mean_by_group,
    partition_by,
    sum_by_group,
)
from src.core.constants import EXTENSION_TO_LANGUAGE
from src.core.types import AnalysisReport, EnrichedPRComment, PRCommentRecord


def language_from_record(record: PRCommentRecord) -> str:
    """Extracts the programming language from a record's file path extension.

    Args:
        record (PRCommentRecord): any record with a path field.

    Returns:
        language (str): language name, or 'unknown' if the extension is unrecognised.
    """
    return EXTENSION_TO_LANGUAGE.get(Path(record.path or "").suffix.lstrip(".").lower(), "unknown")


def _project_type(record: EnrichedPRComment) -> str:
    """Extracts the project type label from a record.

    Args:
        record (EnrichedPRComment): enriched PR comment record.

    Returns:
        project_type (str): LLM-assigned project type label.
    """
    return record.project_type


def _contribution_nature(record: EnrichedPRComment) -> str:
    """Extracts the contribution nature label from a record.

    Args:
        record (EnrichedPRComment): enriched PR comment record.

    Returns:
        contribution_nature (str): LLM-assigned contribution nature label.
    """
    return record.contribution_nature


def _description_clarity(record: EnrichedPRComment) -> str:
    """Extracts the description clarity label from a record.

    Args:
        record (EnrichedPRComment): enriched PR comment record.

    Returns:
        description_clarity (str): LLM-assigned description clarity label.
    """
    return record.description_clarity


def _comment_type(record: EnrichedPRComment) -> str:
    """Extracts the comment type label from a record.

    Args:
        record (EnrichedPRComment): enriched PR comment record.

    Returns:
        comment_type (str): LLM-assigned comment type label.
    """
    return record.comment_type


def _body_char_count(record: EnrichedPRComment) -> float:
    """Counts the number of characters in a record's body.

    Args:
        record (EnrichedPRComment): enriched PR comment record.

    Returns:
        char_count (float): number of characters in the body text.
    """
    return float(len(record.body))


def _body_word_count(record: EnrichedPRComment) -> float:
    """Counts the number of whitespace-separated words in a record's body.

    Args:
        record (EnrichedPRComment): enriched PR comment record.

    Returns:
        word_count (float): number of words in the body text.
    """
    return float(len(record.body.split()))


def _repo_key(record: EnrichedPRComment) -> str:
    """Returns a stable repository identifier for grouping a record's comments.

    Prefers the explicit repo_name; falls back to 'owner/repo' parsed from html_url.

    Args:
        record (EnrichedPRComment): enriched PR comment record.

    Returns:
        repo_key (str): repository identifier, or 'unknown-repo' when none is available.
    """
    if record.repo_name:
        return record.repo_name
    parts = urlparse(record.html_url or "").path.strip("/").split("/")
    return f"{parts[0]}/{parts[1]}" if len(parts) >= 2 and parts[0] else "unknown-repo"


def _infer_repo_language(repo_records: tuple[EnrichedPRComment, ...]) -> str:
    """Infers a repository's language from the dominant known file extension of its comments.

    Counts only recognised languages (ignores 'unknown' extensions); the most frequent
    one wins, with alphabetical tie-breaking for determinism. Returns 'unknown' when no
    comment in the repo touches a recognised code file.

    Args:
        repo_records (tuple[EnrichedPRComment, ...]): all comments belonging to one repo.

    Returns:
        repo_language (str): dominant language name, or 'unknown'.
    """
    known_languages = Counter(language for language in map(language_from_record, repo_records) if language != "unknown")
    if not known_languages:
        return "unknown"
    return min(known_languages, key=lambda language: (-known_languages[language], language))


def _reports_by_repo_language(all_records: tuple[EnrichedPRComment, ...]) -> tuple:
    """Builds one full AnalysisReport per repository language.

    Groups records by repo to infer each repo's language, assigns that language to every
    comment of the repo, then partitions all records by language and aggregates each
    partition independently.

    Args:
        all_records (tuple[EnrichedPRComment, ...]): the full materialised record set.

    Returns:
        sub_reports (tuple): sorted (language, AnalysisReport) pairs.
    """
    language_of_repo = {
        repo: _infer_repo_language(records) for repo, records in partition_by(all_records, _repo_key).items()
    }
    by_language = partition_by(all_records, lambda record: language_of_repo[_repo_key(record)])
    sorted_languages = sorted(by_language)
    return tuple((language, _build_report(by_language[language])) for language in sorted_languages)


def compute_report(records: Iterator[EnrichedPRComment]) -> AnalysisReport:
    """Aggregate a stream of EnrichedPRComment into an AnalysisReport with per-language sub-reports.

    Builds the global report over all records, then attaches one full sub-report per
    repository language (inferred from each repo's dominant file extension), so the GUI
    can stratify by language by selecting a sub-report rather than re-slicing distributions.

    Args:
        records (Iterator[EnrichedPRComment]): enriched stream from the pipeline.

    Returns:
        report (AnalysisReport): global report with by_repo_language populated.
    """
    all_records = tuple(records)
    global_report = _build_report(records=all_records)
    return dataclasses.replace(global_report, by_repo_language=_reports_by_repo_language(all_records))


def _build_report(records: Iterable[EnrichedPRComment]) -> AnalysisReport:
    """Aggregate a stream of EnrichedPRComment into a single AnalysisReport.

    Materializes the stream into a tuple to allow multiple aggregation passes
    without re-iterating the generator. Does not compute per-language sub-reports.

    Args:
        records (Iterator[EnrichedPRComment]): enriched stream from the pipeline.

    Returns:
        report (AnalysisReport): complete report with distributions and metrics.
    """
    all_records = tuple(records)
    with_body = tuple(filter(lambda r: r.body is not None, all_records))

    return AnalysisReport(
        total_records=count_records(records=all_records),
        language_distribution=group_count(
            records=all_records,
            key_extractor=language_from_record,
        ),
        project_type_distribution=group_count(records=all_records, key_extractor=_project_type),
        contribution_nature_distribution=group_count(records=all_records, key_extractor=_contribution_nature),
        clarity_distribution=group_count(records=all_records, key_extractor=_description_clarity),
        comment_type_distribution=group_count(records=all_records, key_extractor=_comment_type),
        mean_body_length=mean_by(records=with_body, extractor=_body_char_count),
        author_activity=group_count(records=all_records, key_extractor=lambda r: r.user),
        mean_body_length_by_language=mean_by_group(
            records=with_body, group_extractor=language_from_record, value_extractor=_body_char_count
        ),
        mean_body_length_by_project_type=mean_by_group(
            records=with_body, group_extractor=_project_type, value_extractor=_body_char_count
        ),
        mean_body_length_by_nature=mean_by_group(
            records=with_body, group_extractor=_contribution_nature, value_extractor=_body_char_count
        ),
        mean_word_count=mean_by(records=with_body, extractor=_body_word_count),
        mean_word_count_by_language=mean_by_group(
            records=with_body, group_extractor=language_from_record, value_extractor=_body_word_count
        ),
        mean_word_count_by_project_type=mean_by_group(
            records=with_body, group_extractor=_project_type, value_extractor=_body_word_count
        ),
        mean_word_count_by_nature=mean_by_group(
            records=with_body, group_extractor=_contribution_nature, value_extractor=_body_word_count
        ),
        clarity_by_project_type=group_count_by(
            records=all_records, group_extractor=_project_type, value_extractor=_description_clarity
        ),
        clarity_by_nature=group_count_by(
            records=all_records, group_extractor=_contribution_nature, value_extractor=_description_clarity
        ),
        clarity_by_language=group_count_by(
            records=all_records, group_extractor=language_from_record, value_extractor=_description_clarity
        ),
        project_type_by_language=group_count_by(
            records=all_records, group_extractor=language_from_record, value_extractor=_project_type
        ),
        contribution_nature_by_language=group_count_by(
            records=all_records, group_extractor=language_from_record, value_extractor=_contribution_nature
        ),
        contribution_nature_by_project_type=group_count_by(
            records=all_records, group_extractor=_project_type, value_extractor=_contribution_nature
        ),
        project_type_by_contribution_nature=group_count_by(
            records=all_records, group_extractor=_contribution_nature, value_extractor=_project_type
        ),
        total_body_length_by_language=sum_by_group(
            records=with_body, group_extractor=language_from_record, value_extractor=_body_char_count
        ),
        total_word_count_by_language=sum_by_group(
            records=with_body, group_extractor=language_from_record, value_extractor=_body_word_count
        ),
    )
