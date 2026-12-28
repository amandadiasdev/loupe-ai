"""Disk-based persistence for LLM response cache and analysis reports.

Problem: LLM calls are expensive and slow; re-analysing the same dataset
wastes time and API quota.
Approach: two independent caches — cache/llm/ stores raw LLM label strings
keyed by SHA-256 of the prompt; cache/analyzes/ stores serialised
AnalysisReport objects keyed by SHA-256 of the dataset bytes.
Each entry is a single file; writes use a temp-file + rename to be atomic.
"""

import json
import logging
from pathlib import Path
from typing import Optional

from src.core.types import AnalysisReport

logger = logging.getLogger(__name__)


def _pairs_to_list(pairs: tuple) -> list:
    """Converts a tuple of (key, value) pairs to a JSON-serialisable list of lists.

    Args:
        pairs (tuple): tuple of (key, value) pairs, e.g. (("library", 3), ("tool", 1)).

    Returns:
        result (list): list of [key, value] lists safe for json.dumps.
    """
    return [list(p) for p in pairs]


def _groups_to_list(groups: tuple) -> list:
    """Converts a nested (group, distribution) tuple to a JSON-serialisable list.

    Args:
        groups (tuple): tuple of (group_key, ((label, count), ...)) entries.

    Returns:
        result (list): list of [group_key, [[label, count], ...]] lists safe for json.dumps.
    """
    return [[g, [list(p) for p in dist]] for g, dist in groups]


def _list_to_pairs(lst: list) -> tuple:
    """Reconstructs a tuple of (key, value) pairs from a list of lists.

    Args:
        lst (list): list of [key, value] lists, as stored in JSON.

    Returns:
        pairs (tuple): tuple of (key, value) tuples.
    """
    return tuple(tuple(pair) for pair in lst)


def _list_to_nested(lst: list) -> tuple:
    """Reconstructs a nested (group, distribution) tuple from a list of lists.

    Args:
        lst (list): list of [group_key, [[label, count], ...]] lists, as stored in JSON.

    Returns:
        nested (tuple): tuple of (group_key, ((label, count), ...)) entries.
    """
    return tuple((g, tuple(tuple(p) for p in dist)) for g, dist in lst)


def save_llm_response(key: str, value: str, cache_dir: Path) -> None:
    """Writes a raw LLM label to disk under cache_dir/{key}.txt.

    Args:
        key (str): SHA-256 hex digest that identifies the prompt.
        value (str): label string returned by the LLM.
        cache_dir (Path): directory where the file will be written.

    Returns: None
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f"{key}.tmp"
    tmp.write_text(value, encoding="utf-8")
    tmp.rename(cache_dir / f"{key}.txt")
    logger.debug("llm cache write %s", key)


def load_llm_response(key: str, cache_dir: Path) -> Optional[str]:
    """Reads a cached LLM label from disk, or returns None on miss.

    Args:
        key (str): SHA-256 hex digest that identifies the prompt.
        cache_dir (Path): directory where cached files are stored.

    Returns:
        value (Optional[str]): cached label, or None if not found.
    """
    path = cache_dir / f"{key}.txt"
    if not path.exists():
        return None
    logger.debug("llm cache hit %s", key)
    return path.read_text(encoding="utf-8")


def _report_to_dict(report: AnalysisReport) -> dict:
    """Converts an AnalysisReport to a JSON-serialisable dict.

    Args:
        report (AnalysisReport): report to serialise.

    Returns:
        data (dict): plain dict with nested lists; json.dumps serialises them as JSON arrays.
    """
    return {
        "total_records": report.total_records,
        "language_distribution": _pairs_to_list(report.language_distribution),
        "project_type_distribution": _pairs_to_list(report.project_type_distribution),
        "contribution_nature_distribution": _pairs_to_list(report.contribution_nature_distribution),
        "clarity_distribution": _pairs_to_list(report.clarity_distribution),
        "mean_body_length": report.mean_body_length,
        "author_activity": _pairs_to_list(report.author_activity),
        "comment_type_distribution": _pairs_to_list(report.comment_type_distribution),
        "mean_body_length_by_language": _pairs_to_list(report.mean_body_length_by_language),
        "mean_body_length_by_project_type": _pairs_to_list(report.mean_body_length_by_project_type),
        "mean_body_length_by_nature": _pairs_to_list(report.mean_body_length_by_nature),
        "mean_word_count": report.mean_word_count,
        "mean_word_count_by_language": _pairs_to_list(report.mean_word_count_by_language),
        "mean_word_count_by_project_type": _pairs_to_list(report.mean_word_count_by_project_type),
        "mean_word_count_by_nature": _pairs_to_list(report.mean_word_count_by_nature),
        "clarity_by_project_type": _groups_to_list(report.clarity_by_project_type),
        "clarity_by_nature": _groups_to_list(report.clarity_by_nature),
        "clarity_by_language": _groups_to_list(report.clarity_by_language),
        "project_type_by_language": _groups_to_list(report.project_type_by_language),
        "contribution_nature_by_language": _groups_to_list(report.contribution_nature_by_language),
        "contribution_nature_by_project_type": _groups_to_list(report.contribution_nature_by_project_type),
        "project_type_by_contribution_nature": _groups_to_list(report.project_type_by_contribution_nature),
        "total_body_length_by_language": _pairs_to_list(report.total_body_length_by_language),
        "total_word_count_by_language": _pairs_to_list(report.total_word_count_by_language),
        "by_repo_language": [
            [language, _report_to_dict(sub_report)] for language, sub_report in report.by_repo_language
        ],
    }


def _dict_to_report(data: dict) -> AnalysisReport:
    """Reconstructs an AnalysisReport from a deserialised dict.

    Args:
        data (dict): plain dict produced by _report_to_dict.

    Returns:
        report (AnalysisReport): reconstructed frozen dataclass.
    """
    return AnalysisReport(
        total_records=data["total_records"],
        language_distribution=_list_to_pairs(data["language_distribution"]),
        project_type_distribution=_list_to_pairs(data["project_type_distribution"]),
        contribution_nature_distribution=_list_to_pairs(data["contribution_nature_distribution"]),
        clarity_distribution=_list_to_pairs(data["clarity_distribution"]),
        mean_body_length=data["mean_body_length"],
        author_activity=_list_to_pairs(data["author_activity"]),
        comment_type_distribution=_list_to_pairs(data.get("comment_type_distribution", [])),
        mean_body_length_by_language=_list_to_pairs(data.get("mean_body_length_by_language", [])),
        mean_body_length_by_project_type=_list_to_pairs(data.get("mean_body_length_by_project_type", [])),
        mean_body_length_by_nature=_list_to_pairs(data.get("mean_body_length_by_nature", [])),
        mean_word_count=data.get("mean_word_count"),
        mean_word_count_by_language=_list_to_pairs(data.get("mean_word_count_by_language", [])),
        mean_word_count_by_project_type=_list_to_pairs(data.get("mean_word_count_by_project_type", [])),
        mean_word_count_by_nature=_list_to_pairs(data.get("mean_word_count_by_nature", [])),
        clarity_by_project_type=_list_to_nested(data.get("clarity_by_project_type", [])),
        clarity_by_nature=_list_to_nested(data.get("clarity_by_nature", [])),
        clarity_by_language=_list_to_nested(data.get("clarity_by_language", [])),
        project_type_by_language=_list_to_nested(data.get("project_type_by_language", [])),
        contribution_nature_by_language=_list_to_nested(data.get("contribution_nature_by_language", [])),
        contribution_nature_by_project_type=_list_to_nested(data.get("contribution_nature_by_project_type", [])),
        project_type_by_contribution_nature=_list_to_nested(data.get("project_type_by_contribution_nature", [])),
        total_body_length_by_language=_list_to_pairs(data.get("total_body_length_by_language", [])),
        total_word_count_by_language=_list_to_pairs(data.get("total_word_count_by_language", [])),
        by_repo_language=tuple(
            (language, _dict_to_report(sub_data)) for language, sub_data in data.get("by_repo_language", [])
        ),
    )


def save_report(key: str, report: AnalysisReport, cache_dir: Path) -> None:
    """Serialises an AnalysisReport to disk under cache_dir/{key}.json.

    Args:
        key (str): SHA-256 hex digest that identifies the dataset.
        report (AnalysisReport): report to persist.
        cache_dir (Path): directory where the file will be written.

    Returns: None
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f"{key}.tmp"
    tmp.write_text(
        json.dumps(_report_to_dict(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.rename(cache_dir / f"{key}.json")
    logger.debug("report cache write %s", key)


def load_report(key: str, cache_dir: Path) -> Optional[AnalysisReport]:
    """Reads a cached AnalysisReport from disk, or returns None on miss.

    Args:
        key (str): SHA-256 hex digest that identifies the dataset.
        cache_dir (Path): directory where cached files are stored.

    Returns:
        report (Optional[AnalysisReport]): cached report, or None if not found.
    """
    path = cache_dir / f"{key}.json"
    if not path.exists():
        return None
    logger.debug("report cache hit %s", key)
    return _dict_to_report(json.loads(path.read_text(encoding="utf-8")))
