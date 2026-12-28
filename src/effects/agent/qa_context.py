"""Renders an AnalysisReport into a compact text block for the Q&A prompt.

Problem: the Q&A must answer questions about an AnalysisReport on any chat model,
including ones without tool-calling support.
Approach: instead of exposing the report through agent tools, serialize the already
aggregated data into a plain-text summary and place it directly in the prompt
(context-stuffing). No I/O, no LLM calls — just reads of data the pipeline computed.
"""

from typing import Optional

from src.core.types import AnalysisReport, MeanByGroup, NestedDist


def _fmt(value: object) -> str:
    """Formats a metric value for the prompt: floats to two decimals, None as 'n/a'.

    Args:
        value (object): a count (int), a mean (float), or None.

    Returns:
        text (str): the value rendered for display.
    """
    if value is None:
        return "n/a"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def _render_pairs(pairs: object) -> str:
    """Renders a flat (label, value) sequence as 'a: 1, b: 2', or 'none' when empty.

    Args:
        pairs (object): a Distribution or MeanByGroup tuple of (label, value) pairs.

    Returns:
        text (str): the rendered line.
    """
    if not pairs:
        return "none"
    return ", ".join(f"{label}: {_fmt(value)}" for label, value in pairs)


def _render_nested(nested: NestedDist) -> str:
    """Renders a two-level breakdown as 'outer {inner: n, ...}; ...', or 'none' when empty.

    Args:
        nested (NestedDist): tuple of (outer_label, inner Distribution) pairs.

    Returns:
        text (str): the rendered line.
    """
    if not nested:
        return "none"
    return "; ".join(f"{outer} {{{_render_pairs(inner)}}}" for outer, inner in nested)


def _labeled_block(title: str, rows: tuple[tuple[str, str], ...]) -> str:
    """Assembles a titled block of '- label: value' lines.

    Args:
        title (str): the section heading.
        rows (tuple[tuple[str, str], ...]): (label, already-rendered value) pairs.

    Returns:
        block (str): the title followed by one line per row.
    """
    lines = "\n".join(f"- {label}: {value}" for label, value in rows)
    return f"{title}:\n{lines}"


def _overview_block(report: AnalysisReport) -> str:
    """Renders dataset-wide totals and means.

    Args:
        report (AnalysisReport): aggregated pipeline output.

    Returns:
        block (str): the overview lines.
    """
    rows = (
        ("Total records", str(report.total_records)),
        ("Mean body length", _fmt(report.mean_body_length)),
        ("Mean word count", _fmt(report.mean_word_count)),
    )
    return _labeled_block(title="Overview", rows=rows)


def _distributions_block(report: AnalysisReport) -> str:
    """Renders the label-to-count distribution of every main dimension.

    Args:
        report (AnalysisReport): aggregated pipeline output.

    Returns:
        block (str): the distributions lines.
    """
    rows = (
        ("Language", _render_pairs(report.language_distribution)),
        ("Project type", _render_pairs(report.project_type_distribution)),
        ("Contribution nature", _render_pairs(report.contribution_nature_distribution)),
        ("Description clarity", _render_pairs(report.clarity_distribution)),
        ("Comment type", _render_pairs(report.comment_type_distribution)),
        ("Author activity", _render_pairs(report.author_activity)),
    )
    return _labeled_block(title="Distributions (count per label)", rows=rows)


def _means_block(title: str, named_groups: tuple[tuple[str, MeanByGroup], ...]) -> str:
    """Renders a metric's mean grouped by each dimension.

    Args:
        title (str): the section heading, e.g. 'Mean body length by group'.
        named_groups (tuple[tuple[str, MeanByGroup], ...]): (dimension name, means) pairs.

    Returns:
        block (str): the means lines.
    """
    rows = tuple((f"By {name}", _render_pairs(pairs)) for name, pairs in named_groups)
    return _labeled_block(title=title, rows=rows)


def _cross_breakdowns_block(report: AnalysisReport) -> str:
    """Renders every two-level cross-breakdown the report holds.

    Args:
        report (AnalysisReport): aggregated pipeline output.

    Returns:
        block (str): the cross-breakdown lines.
    """
    rows = (
        ("Clarity by project type", _render_nested(report.clarity_by_project_type)),
        ("Clarity by contribution nature", _render_nested(report.clarity_by_nature)),
        ("Clarity by language", _render_nested(report.clarity_by_language)),
        ("Project type by language", _render_nested(report.project_type_by_language)),
        ("Contribution nature by language", _render_nested(report.contribution_nature_by_language)),
        ("Contribution nature by project type", _render_nested(report.contribution_nature_by_project_type)),
        ("Project type by contribution nature", _render_nested(report.project_type_by_contribution_nature)),
    )
    return _labeled_block(title="Cross-breakdowns (count per outer -> inner label)", rows=rows)


def render_report_context(report: AnalysisReport) -> str:
    """Serializes the whole aggregated report into a plain-text block for the prompt.

    Args:
        report (AnalysisReport): aggregated pipeline output to answer questions about.

    Returns:
        context (str): a compact, human-readable summary of every metric in the report.
    """
    body_means = _means_block(
        title="Mean body length by group",
        named_groups=(
            ("language", report.mean_body_length_by_language),
            ("project type", report.mean_body_length_by_project_type),
            ("contribution nature", report.mean_body_length_by_nature),
        ),
    )
    word_means = _means_block(
        title="Mean word count by group",
        named_groups=(
            ("language", report.mean_word_count_by_language),
            ("project type", report.mean_word_count_by_project_type),
            ("contribution nature", report.mean_word_count_by_nature),
        ),
    )
    blocks = (
        _overview_block(report=report),
        _distributions_block(report=report),
        body_means,
        word_means,
        _cross_breakdowns_block(report=report),
    )
    context = "\n\n".join(blocks)
    return context
