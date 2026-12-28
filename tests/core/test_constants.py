"""Tests for display label constants."""

from src.core.constants import FIELD_DISPLAY_NAMES, FIELD_SECTION_ORDER


def test_field_display_names_covers_all_us06_fields():
    for field in (
        "mean_body_length_by_language",
        "mean_body_length_by_project_type",
        "mean_body_length_by_nature",
        "mean_word_count",
        "mean_word_count_by_language",
        "mean_word_count_by_project_type",
        "mean_word_count_by_nature",
    ):
        assert field in FIELD_DISPLAY_NAMES


def test_field_display_names_covers_all_us07_fields():
    for field in ("clarity_by_project_type", "clarity_by_nature", "clarity_by_language"):
        assert field in FIELD_DISPLAY_NAMES


def test_field_section_order_is_tuple():
    assert isinstance(FIELD_SECTION_ORDER, tuple)


def test_field_section_order_contains_all_display_names():
    for field in FIELD_DISPLAY_NAMES:
        assert field in FIELD_SECTION_ORDER
