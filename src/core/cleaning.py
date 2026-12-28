"""
Pure cleaning stage: normalizes whitespace and removes records with empty bodies.

Problem
-------
Sending records with empty or null descriptions to the LLM wastes API calls and
produces meaningless classifications. Inconsistent whitespace also skews body-length
filters applied downstream.

Approach
--------
A map() pass normalizes each body, followed by a filter() pass that discards
records whose body is empty after normalization. Both passes are lazy.
"""

import dataclasses
from typing import Iterator

from src.core.types import PRCommentRecord


def clean_stage(*, records: Iterator[PRCommentRecord]) -> Iterator[PRCommentRecord]:
    """Normalizes whitespace and removes records with empty bodies.

    Args:
        records (Iterator[PRCommentRecord]): raw stream from ingestion.

    Returns:
        Iterator[PRCommentRecord]: stream with normalized, non-empty bodies.
    """

    def normalize(record: PRCommentRecord) -> PRCommentRecord:
        clean_body = " ".join(record.body.split()) if record.body else ""
        return dataclasses.replace(record, body=clean_body)

    return filter(lambda r: bool(r.body), map(normalize, records))
