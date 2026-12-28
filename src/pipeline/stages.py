"""Pipeline stage functions for the LoupeAI analysis pipeline.

Problem: the pipeline needs composable, independently testable steps.
Approach: each stage is a pure function that takes a record stream and
returns a transformed stream. Stages are combined in runner.py using
functools.reduce to wire the full clean -> filter -> enrich flow.
"""

from typing import Iterator, Optional

from src.core.metrics import language_from_record
from src.core.types import EnrichedPRCommentStream, PRCommentStream, PRCommentRecord
from src.core.filters import filter_by_project_type, filter_by_contribution_nature, filter_by_clarity
from src.effects.agent.classifiers import enrich_record


def filter_stage(
    *,
    records: PRCommentStream,
    language: Optional[str] = None,
    min_body_length: int = 0,
) -> Iterator[PRCommentRecord]:
    """Filters records before LLM enrichment by language and minimum body length.

    Applies extension-based language filtering and body-length filtering lazily,
    preserving the stream semantics required by the functional pipeline.

    Args:
        records (PRCommentStream): cleaned input stream.
        language (Optional[str]): keep only records whose extension maps to
            this language. None keeps all records.
        min_body_length (int): discard records whose body length is below
            this value. Default: 0.

    Returns:
        Iterator[PRCommentRecord]: lazy filtered stream.
    """

    records = (
        (record for record in records if language_from_record(record) == language) if language is not None else records
    )

    return (record for record in records if record.body is not None and len(record.body) >= min_body_length)


def enrich_stage(*, records: PRCommentStream) -> EnrichedPRCommentStream:
    """Applies LLM enrichment to each record in the stream.

    Uses map() to keep evaluation lazy — the LLM is only called
    when the next record is consumed by the pipeline.

    Args:
        records (PRCommentStream): clean stream of PRCommentRecord.

    Returns:
        EnrichedPRCommentStream: lazy stream of EnrichedPRComment.
    """
    return map(enrich_record, records)


def enrich_filter_stage(
    *,
    records: EnrichedPRCommentStream,
    project_type: Optional[str] = None,
    contribution_nature: Optional[str] = None,
    clarity: Optional[str] = None,
) -> EnrichedPRCommentStream:
    """Filters an EnrichedPRCommentStream by semantic LLM labels.

    Applied after enrich_stage. None values disable the corresponding filter.

    Args:
        records (EnrichedPRCommentStream): enriched stream from enrich_stage.
        project_type (Optional[str]): keep only records with this project type.
        contribution_nature (Optional[str]): keep only records with this nature.
        clarity (Optional[str]): keep only records with this clarity level.

    Returns:
        EnrichedPRCommentStream: filtered stream of EnrichedPRComment.
    """
    return (
        r
        for r in records
        if filter_by_project_type(record=r, project_type=project_type)
        and filter_by_contribution_nature(record=r, contribution_nature=contribution_nature)
        and filter_by_clarity(record=r, clarity=clarity)
    )
