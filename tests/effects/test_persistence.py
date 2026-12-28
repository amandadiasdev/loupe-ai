"""Tests for AnalysisReport disk serialization round-trips.

These guard against the serializer silently dropping a report field — the failure mode that
left comment_type_distribution empty after a cache round-trip.
"""

from dataclasses import fields

from src.core.types import AnalysisReport
from src.effects.persistence import _dict_to_report, _report_to_dict


def make_report() -> AnalysisReport:
    """Builds a small fully-populated report for round-trip checks."""
    return AnalysisReport(
        total_records=3,
        language_distribution=(("Go", 3),),
        project_type_distribution=(("tool", 3),),
        contribution_nature_distribution=(("feature", 3),),
        clarity_distribution=(("good", 3),),
        mean_body_length=100.0,
        author_activity=(("alice", 3),),
        comment_type_distribution=(("code improvement", 2), ("bug fix", 1)),
    )


def test_round_trip_preserves_comment_type_distribution():
    restored = _dict_to_report(_report_to_dict(make_report()))
    assert restored.comment_type_distribution == (("code improvement", 2), ("bug fix", 1))


def test_serializer_covers_every_report_field():
    report_field_names = {field.name for field in fields(AnalysisReport)}
    serialized_keys = set(_report_to_dict(make_report()).keys())
    assert serialized_keys == report_field_names
