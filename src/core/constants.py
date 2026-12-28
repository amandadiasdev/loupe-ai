"""
Immutable domain constants used across the pull request analysis pipeline.
"""

from types import MappingProxyType

EXTENSION_TO_LANGUAGE: MappingProxyType[str, str] = MappingProxyType(
    {"py": "Python", "java": "Java", "js": "JavaScript", "ts": "TypeScript", "go": "Go"}
)

KNOWN_LANGUAGES: frozenset[str] = frozenset(EXTENSION_TO_LANGUAGE.values())

PROJECT_TYPES = frozenset({"library", "application", "tool", "framework", "data", "devops", "other"})

CONTRIBUTION_NATURES = frozenset({"bug fix", "feature", "documentation", "refactoring", "test", "other"})

CLARITY_LEVELS = frozenset({"insufficient", "basic", "good", "excellent"})

COMMENT_TYPES = frozenset({"approval", "change-request", "question", "nitpick", "discussion", "other"})

CLARITY_STYLE: MappingProxyType[str, str] = MappingProxyType(
    {
        "insufficient": "grey50",
        "basic": "yellow",
        "good": "blue",
        "excellent": "bright_blue",
    }
)

NATURE_STYLE: MappingProxyType[str, str] = MappingProxyType(
    {
        "bug fix": "bright_magenta",
        "feature": "bright_blue",
        "documentation": "blue",
        "refactoring": "magenta",
        "test": "steel_blue1",
        "other": "grey50",
    }
)

COMMENT_TYPE_STYLE: MappingProxyType[str, str] = MappingProxyType(
    {
        "approval": "bright_green",
        "change-request": "bright_red",
        "question": "yellow",
        "nitpick": "grey50",
        "discussion": "cyan",
        "other": "grey42",
    }
)

TYPE_STYLE: MappingProxyType[str, str] = MappingProxyType(
    {
        "library": "blue",
        "application": "bright_blue",
        "tool": "magenta",
        "framework": "bright_magenta",
        "data": "steel_blue1",
        "devops": "grey50",
        "other": "grey42",
    }
)

FIELD_DISPLAY_NAMES: MappingProxyType[str, str] = MappingProxyType(
    {
        "total_records": "Total PRs",
        "language_distribution": "PRs by Language",
        "project_type_distribution": "PRs by Project Type",
        "contribution_nature_distribution": "PRs by Contribution Nature",
        "clarity_distribution": "PRs by Description Clarity",
        "comment_type_distribution": "PRs by Comment Type",
        "mean_body_length": "Avg. Description Length (chars)",
        "author_activity": "Most Active Authors",
        "mean_body_length_by_language": "Avg. Description Length by Language (chars)",
        "mean_body_length_by_project_type": "Avg. Description Length by Project Type (chars)",
        "mean_body_length_by_nature": "Avg. Description Length by Nature (chars)",
        "mean_word_count": "Avg. Word Count",
        "mean_word_count_by_language": "Avg. Word Count by Language",
        "mean_word_count_by_project_type": "Avg. Word Count by Project Type",
        "mean_word_count_by_nature": "Avg. Word Count by Nature",
        "clarity_by_project_type": "Description Clarity by Project Type",
        "clarity_by_nature": "Description Clarity by Contribution Nature",
        "clarity_by_language": "Description Clarity by Language",
    }
)

FIELD_SECTION_ORDER: tuple[str, ...] = (
    "total_records",
    "mean_body_length",
    "mean_word_count",
    "language_distribution",
    "project_type_distribution",
    "contribution_nature_distribution",
    "clarity_distribution",
    "comment_type_distribution",
    "mean_body_length_by_language",
    "mean_body_length_by_project_type",
    "mean_body_length_by_nature",
    "mean_word_count_by_language",
    "mean_word_count_by_project_type",
    "mean_word_count_by_nature",
    "clarity_by_project_type",
    "clarity_by_nature",
    "clarity_by_language",
    "author_activity",
)
