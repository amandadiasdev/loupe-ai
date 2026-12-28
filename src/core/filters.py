"""
Post-LLM semantic filter functions for EnrichedPRComment streams.

Problem
After LLM enrichment, the pipeline needs to filter records by semantic labels
before aggregation, enabling stratified analysis by project type, contribution
nature, and description clarity.

Approach
Each filter is a pure function that receives a single EnrichedPRComment and a
filter value, returning True when the record matches or the filter is None.
"""

import dataclasses
from typing import Optional
from src.core.types import AnalysisReport, EnrichedPRComment


def filter_by_project_type(*, record: EnrichedPRComment, project_type: Optional[str]) -> bool:
    """Returns True if the record matches the project type filter, or if filter is None.

    Args:
        record (EnrichedPRComment): enriched record from the LLM stage.
        project_type (Optional[str]): project type to filter by, or None to pass all.

    Returns:
        True if the record passes the filter, False otherwise.
    """
    return project_type is None or record.project_type == project_type


def filter_by_contribution_nature(*, record: EnrichedPRComment, contribution_nature: Optional[str]) -> bool:
    """Returns True if the record matches the contribution nature filter, or if filter is None.

    Args:
        record (EnrichedPRComment): enriched record from the LLM stage.
        contribution_nature (Optional[str]): contribution nature to filter by, or None to pass all.

    Returns:
        True if the record passes the filter, False otherwise.
    """
    return contribution_nature is None or record.contribution_nature == contribution_nature


def filter_by_clarity(*, record: EnrichedPRComment, clarity: Optional[str]) -> bool:
    """Returns True if the record matches the clarity filter, or if filter is None.

    Args:
        record (EnrichedPRComment): enriched record from the LLM stage.
        clarity (Optional[str]): clarity level to filter by, or None to pass all.

    Returns:
        True if the record passes the filter, False otherwise.
    """
    return clarity is None or record.description_clarity == clarity


def _empty_report() -> AnalysisReport:
    """Returns a zeroed AnalysisReport, used when a requested language has no records.

    Args: none

    Returns:
        report (AnalysisReport): report with zero records and empty distributions.
    """
    return AnalysisReport(
        total_records=0,
        language_distribution=(),
        project_type_distribution=(),
        contribution_nature_distribution=(),
        clarity_distribution=(),
        mean_body_length=None,
        author_activity=(),
    )


def filter_report(
    report: AnalysisReport,
    *,
    project_type: Optional[str] = None,
    contribution_nature: Optional[str] = None,
    clarity: Optional[str] = None,
    language: Optional[str] = None,
) -> AnalysisReport:
    """Returns a new AnalysisReport with a subset of its fields recomputed for the requested filters.

    Language selects a pre-computed sub-report as the base. The remaining filters (project_type,
    contribution_nature, clarity) are applied using pre-computed cross-tab fields
    (contribution_nature_by_project_type, project_type_by_contribution_nature,
    clarity_by_project_type, clarity_by_nature).

    Limitation: only total_records, project_type_distribution, contribution_nature_distribution,
    and clarity_distribution are recomputed to describe the filtered subset. Every other field
    (language_distribution, author_activity, mean_body_length, comment_type_distribution, and all
    *_by_* cross-tabs) is copied unchanged from the base report and still describes the full base,
    not the filtered subset. Callers that display those fields under an active filter will show
    base-level numbers, which can contradict the filtered total_records.

    Args:
        report (AnalysisReport): the report to filter (its by_repo_language holds sub-reports).
        project_type (Optional[str]): keep only records with this project type. None = keep all.
        contribution_nature (Optional[str]): keep only records with this nature. None = keep all.
        clarity (Optional[str]): keep only records with this clarity level. None = keep all.
        language (Optional[str]): select the sub-report for this repo language. None = global report.

    Returns:
        filtered_report (AnalysisReport): new immutable AnalysisReport for the intersection.
    """

    def _keep(
        dist: tuple[tuple[str, int], ...],
        label: Optional[str],
    ) -> tuple[tuple[str, int], ...]:
        if label is None:
            return dist
        return tuple(entry for entry in dist if entry[0] == label)

    def _lookup_nested(
        nested_dist: tuple,
        key: str,
    ) -> tuple[tuple[str, int], ...]:
        return dict(nested_dist).get(key, ())

    base = report if language is None else dict(report.by_repo_language).get(language, _empty_report())

    if project_type is not None and contribution_nature is not None:
        nat_for_pt = _lookup_nested(base.contribution_nature_by_project_type, project_type)
        intersection_count = dict(nat_for_pt).get(contribution_nature, 0)
        new_pt_dist = ((project_type, intersection_count),) if intersection_count > 0 else ()
        new_nat_dist = ((contribution_nature, intersection_count),) if intersection_count > 0 else ()
        new_total = intersection_count
        new_clarity = _keep(base.clarity_distribution, clarity)
    elif project_type is not None:
        nat_for_pt = _lookup_nested(base.contribution_nature_by_project_type, project_type)
        pt_count = dict(base.project_type_distribution).get(project_type, 0)
        new_pt_dist = ((project_type, pt_count),) if pt_count > 0 else ()
        new_nat_dist = nat_for_pt
        new_total = pt_count
        new_clarity = _keep(_lookup_nested(base.clarity_by_project_type, project_type), clarity)
    elif contribution_nature is not None:
        pt_for_nat = _lookup_nested(base.project_type_by_contribution_nature, contribution_nature)
        nat_count = dict(base.contribution_nature_distribution).get(contribution_nature, 0)
        new_pt_dist = pt_for_nat
        new_nat_dist = ((contribution_nature, nat_count),) if nat_count > 0 else ()
        new_total = nat_count
        new_clarity = _keep(_lookup_nested(base.clarity_by_nature, contribution_nature), clarity)
    else:
        new_pt_dist = base.project_type_distribution
        new_nat_dist = base.contribution_nature_distribution
        new_total = base.total_records
        new_clarity = _keep(base.clarity_distribution, clarity)

    return dataclasses.replace(
        base,
        total_records=new_total,
        project_type_distribution=new_pt_dist,
        contribution_nature_distribution=new_nat_dist,
        clarity_distribution=new_clarity,
    )
