"""Serialisation of an AnalysisReport into downloadable export formats.

Problem: the GUI and CLI need to hand the user a finished report as a file
(CSV, JSON, Markdown, or PDF), not as an in-memory dataclass.
Approach: one pure function per format (to_csv, to_json, to_markdown, to_pdf)
that takes an AnalysisReport and returns the encoded string or bytes. The PDF
path assembles a reportlab document from small, pure flowable-builder helpers.
Key decision: every function returns the encoded result in memory and writes
nothing to disk — the caller (Streamlit download button / CLI) owns persistence.
"""

import csv
import io
import json
import re
from dataclasses import asdict, dataclass
from itertools import chain
from typing import Any, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.core.types import AnalysisReport

_ACCENT_HEX = "#2E6DA4"
_STAT_HEX = "#1E7F4F"
_HEADER_BG = colors.HexColor("#1E3A5F")
_ROW_ALT_BG = colors.HexColor("#EEF2F7")
_ACCENT = colors.HexColor(_ACCENT_HEX)

_FILTER_LABELS = (
    ("language", "language"),
    ("project_type", "project type"),
    ("contribution_nature", "contribution nature"),
    ("clarity", "clarity"),
)
_INACTIVE_FILTER_VALUES = (None, "All", "")

DistributionRow = tuple[str, int]
NestedDistEntry = tuple[str, tuple[DistributionRow, ...]]
NestedDist = tuple[NestedDistEntry, ...]
FlatRow = tuple[str, str, int]
TableConfig = tuple[str, tuple[str, ...], tuple]


@dataclass(frozen=True)
class PdfStyles:
    """Named PDF paragraph styles for title, subtitle, section headings, and body text."""

    title: ParagraphStyle
    subtitle: ParagraphStyle
    section: ParagraphStyle
    body: ParagraphStyle


def _build_pdf_styles() -> PdfStyles:
    """Returns named PDF paragraph styles for document layout.

    Args: none

    Returns:
        styles (PdfStyles): ParagraphStyle instances for title, subtitle, and section headings.
    """
    base = getSampleStyleSheet()
    return PdfStyles(
        title=ParagraphStyle("title", parent=base["Title"], textColor=_HEADER_BG, fontSize=22, spaceAfter=6),
        subtitle=ParagraphStyle("subtitle", parent=base["Normal"], textColor=colors.grey, fontSize=11, spaceAfter=16),
        section=ParagraphStyle(
            "section", parent=base["Heading2"], textColor=_ACCENT, fontSize=13, spaceBefore=14, spaceAfter=6
        ),
        body=ParagraphStyle(
            "body", parent=base["Normal"], textColor=colors.HexColor("#333333"), fontSize=10.5, leading=15, spaceAfter=6
        ),
    )


def _build_pdf_table(header: tuple[str, ...], rows: tuple[tuple[Any, ...], ...]) -> Table:
    """Builds a styled reportlab Table from a header and row tuples.

    Args:
        header (tuple[str, ...]): column header labels.
        rows (tuple[tuple[Any, ...], ...]): data rows; floats are formatted to one decimal place.

    Returns:
        table (Table): styled reportlab Table ready to add to a Story.
    """
    formatted_rows = tuple(map(lambda row: tuple(map(_format_cell, row)), rows))
    table_data = (header,) + formatted_rows

    total_width = 14 * cm
    col_widths = tuple(total_width / len(header) for _ in header)

    row_styles = tuple(
        map(
            lambda row_index: (
                ("BACKGROUND", (0, row_index), (-1, row_index), _ROW_ALT_BG)
                if row_index % 2 == 0
                else ("BACKGROUND", (0, row_index), (-1, row_index), colors.white)
            ),
            range(1, len(table_data)),
        )
    )
    base_styles = (
        ("BACKGROUND", (0, 0), (-1, 0), _HEADER_BG),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 11),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 10),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), (_ROW_ALT_BG, colors.white)),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCCCCC")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    )
    table = Table(table_data, colWidths=col_widths)
    table.setStyle(TableStyle(base_styles + row_styles))
    return table


def _format_cell(value: Any) -> str:
    """Formats a single table cell value: floats get one decimal place, everything else is str().

    Args:
        value (Any): raw cell value from an AnalysisReport field.

    Returns:
        formatted (str): string representation suitable for a PDF table cell.
    """
    return f"{value:.1f}" if isinstance(value, float) else str(value)


def nested_dist_to_rows(nested: NestedDist) -> tuple[FlatRow, ...]:
    """Flattens a nested distribution into (group, label, count) rows.
    Used to render clarity_by_project_type, clarity_by_nature and
    clarity_by_language as flat tables in GUI, CLI and export functions.

    Args:
        nested: each element is (group_key, ((label, count), ...)).

    Returns:
        rows: tuple of (group, label, count) triples, preserving order.
    """
    mapped_groups = map(
        lambda group_tuple: map(
            lambda label_tuple: (group_tuple[0], label_tuple[0], label_tuple[1]),
            group_tuple[1],
        ),
        nested,
    )

    return tuple(chain.from_iterable(mapped_groups))


def dist_to_rows(category_name: str, dist_tuple: tuple) -> map:
    """Converts a distribution tuple into an iterator of CSV-ready row dicts.

    Args:
        category_name (str): name used as the 'category' column value in each row.
        dist_tuple (tuple): tuple of (value, count) pairs from an AnalysisReport field.

    Returns:
        rows (map): lazy iterator of {"category", "value", "count"} dicts.
    """
    return map(
        lambda item: {"category": category_name, "value": item[0], "count": item[1]},
        dist_tuple,
    )


def nested_to_rows(category_name: str, nested_tuple: tuple) -> map:
    """Converts a flattened nested distribution into an iterator of CSV-ready row dicts.

    Args:
        category_name (str): name used as the 'category' column value in each row.
        nested_tuple (tuple): nested distribution tuple, e.g. clarity_by_project_type.

    Returns:
        rows (map): lazy iterator of {"category", "value", "count"} dicts,
            where 'value' combines group and label as "group - label".
    """
    return map(
        lambda item: {
            "category": category_name,
            "value": f"{item[0]} - {item[1]}",
            "count": item[2],
        },
        nested_dist_to_rows(nested_tuple),
    )


def to_csv(report: AnalysisReport) -> str:
    """Serializes an AnalysisReport as a CSV string with category, value, and count columns.

    Args:
        report (AnalysisReport): completed analysis report to export.

    Returns:
        csv_string (str): UTF-8 CSV with header row, one distribution entry per line.
    """
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=["category", "value", "count"])
    writer.writeheader()

    rows = chain(
        dist_to_rows("language_distribution", report.language_distribution),
        dist_to_rows("project_type_distribution", report.project_type_distribution),
        dist_to_rows("contribution_nature_distribution", report.contribution_nature_distribution),
        dist_to_rows("clarity_distribution", report.clarity_distribution),
        dist_to_rows("author_activity", report.author_activity),
        dist_to_rows("mean_body_length_by_language", report.mean_body_length_by_language),
        dist_to_rows("mean_body_length_by_project_type", report.mean_body_length_by_project_type),
        dist_to_rows("mean_body_length_by_nature", report.mean_body_length_by_nature),
        dist_to_rows("mean_word_count_by_language", report.mean_word_count_by_language),
        dist_to_rows("mean_word_count_by_project_type", report.mean_word_count_by_project_type),
        dist_to_rows("mean_word_count_by_nature", report.mean_word_count_by_nature),
        nested_to_rows("clarity_by_project_type", report.clarity_by_project_type),
        nested_to_rows("clarity_by_nature", report.clarity_by_nature),
        nested_to_rows("clarity_by_language", report.clarity_by_language),
    )

    writer.writerows(rows)
    return output.getvalue()


def to_json(report: AnalysisReport) -> str:
    """Serializes an AnalysisReport as a formatted JSON string.

    Args:
        report (AnalysisReport): completed analysis report to export.

    Returns:
        json_string (str): pretty-printed JSON with 2-space indentation.
    """
    return json.dumps(asdict(report), indent=2)


def to_markdown(report: AnalysisReport) -> str:
    """Serializes an AnalysisReport as a Markdown document with one section per metric.

    Args:
        report (AnalysisReport): completed analysis report to export.

    Returns:
        markdown_string (str): Markdown text with level-2 headers and pipe tables.
    """

    def _format_md_cell(cell: Any) -> str:
        return f"{cell:.2f}" if isinstance(cell, float) else str(cell)

    def _format_section(config: TableConfig) -> str:
        """Pure helper to dynamically format a Markdown header and its table."""
        title, headers, rows = config

        if not rows:
            return ""

        header_md = f"## {title}\n\n"
        head = "| " + " | ".join(headers) + " |"
        sep = "|" + "|".join(["---"] * len(headers)) + "|"

        body = "\n".join(map(lambda row: "| " + " | ".join(map(_format_md_cell, row)) + " |", rows))
        return f"{header_md}{head}\n{sep}\n{body}\n\n"

    table_configs = (
        ("Language Distribution", ("Language", "Count"), report.language_distribution),
        ("Project Type Distribution", ("Project Type", "Count"), report.project_type_distribution),
        ("Contribution Nature Distribution", ("Nature", "Count"), report.contribution_nature_distribution),
        ("Clarity Distribution", ("Clarity", "Count"), report.clarity_distribution),
        ("Mean Body Length by Language", ("Language", "Mean Chars"), report.mean_body_length_by_language),
        ("Mean Word Count by Language", ("Language", "Mean Words"), report.mean_word_count_by_language),
        (
            "Clarity Distribution by Project Type",
            ("Project Type", "Clarity", "Count"),
            nested_dist_to_rows(report.clarity_by_project_type),
        ),
        (
            "Clarity Distribution by Nature",
            ("Nature", "Clarity", "Count"),
            nested_dist_to_rows(report.clarity_by_nature),
        ),
        (
            "Clarity Distribution by Language",
            ("Language", "Clarity", "Count"),
            nested_dist_to_rows(report.clarity_by_language),
        ),
    )

    mean_body = f"{report.mean_body_length:.1f}" if report.mean_body_length is not None else "N/A"
    mean_word = f"{report.mean_word_count:.1f}" if report.mean_word_count is not None else "N/A"

    summary = (
        "# Pull Request Analysis Report\n\n"
        "## Summary\n\n"
        f"- **total_records**: {report.total_records}\n"
        f"- **mean_body_length**: {mean_body}\n"
        f"- **mean_word_count**: {mean_word}\n\n"
    )

    table_sections = map(_format_section, table_configs)

    return summary + "".join(table_sections)


def _hl(text: str, color: str = _ACCENT_HEX) -> str:
    """Wraps text in reportlab markup so it renders bold and coloured.

    Args:
        text (str): text to highlight.
        color (str): hex colour for the text. Default: the accent colour.

    Returns:
        markup (str): reportlab inline markup string.
    """
    return f'<b><font color="{color}">{text}</font></b>'


def _markdown_to_pdf_markup(text: str) -> str:
    """Converts a markdown narrative into reportlab-safe inline markup.

    Escapes XML-significant characters first, then turns **bold** spans into <b> tags
    so reportlab Paragraph renders them. Other markdown syntax is left as plain text.

    Args:
        text (str): narrative text, possibly containing **bold** spans.

    Returns:
        markup (str): reportlab-safe string with <b> tags for bold spans.
    """
    escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)


def _dominant_entry(distribution: tuple[tuple[str, int], ...]) -> Optional[tuple[str, float]]:
    """Returns the highest-count label in a distribution and its share of the total.

    Args:
        distribution (tuple[tuple[str, int], ...]): (label, count) pairs.

    Returns:
        dominant (Optional[tuple[str, float]]): (label, share_percent), or None when empty.
    """
    if not distribution:
        return None
    total = sum(count for _, count in distribution)
    top_count = max(count for _, count in distribution)
    top_label = next(label for label, count in distribution if count == top_count)
    share = (top_count / total * 100) if total else 0.0
    return top_label, share


def _active_filter_summary(active_filters: dict) -> str:
    """Builds a highlighted summary line naming the filters currently applied.

    Args:
        active_filters (dict): filter selections; None/'All'/'' means inactive,
            and a min_body_length of 0 means inactive.

    Returns:
        summary (str): reportlab markup naming each active filter, or a no-filter note.
    """
    named = [
        f"{label} = {_hl(active_filters.get(key))}"
        for key, label in _FILTER_LABELS
        if active_filters.get(key) not in _INACTIVE_FILTER_VALUES
    ]
    min_length = active_filters.get("min_body_length", 0)
    if min_length:
        named.append(f"min body length = {_hl(f'{min_length}')}")
    if not named:
        return "No filters applied — showing the full dataset."
    return "Filtered by: " + ", ".join(named) + "."


def _highlights_story(report: AnalysisReport, active_filters: Optional[dict], styles: PdfStyles) -> tuple:
    """Builds the deterministic 'Highlights' PDF section from the filtered report.

    Args:
        report (AnalysisReport): filtered analysis report.
        active_filters (Optional[dict]): active filter selections, or None.
        styles (PdfStyles): named paragraph styles.

    Returns:
        story (tuple): reportlab flowables for the highlights section.
    """
    lines = [f"Showing {_hl(str(report.total_records))} PR comments."]
    if active_filters is not None:
        lines.append(_active_filter_summary(active_filters=active_filters))

    dominant_comment = _dominant_entry(report.comment_type_distribution)
    if dominant_comment is not None:
        label, share = dominant_comment
        lines.append(f"Dominant comment type: {_hl(label, _STAT_HEX)} ({share:.0f}%).")

    dominant_nature = _dominant_entry(report.contribution_nature_distribution)
    if dominant_nature is not None:
        label, share = dominant_nature
        lines.append(f"Most common contribution: {_hl(label, _STAT_HEX)} ({share:.0f}%).")

    if report.mean_body_length is not None:
        lines.append(f"Mean comment length: {_hl(f'{report.mean_body_length:.0f}')} chars.")

    return (
        Paragraph("Highlights", styles.section),
        Paragraph("<br/>".join(lines), styles.body),
        Spacer(1, 0.4 * cm),
    )


def _narrative_story(narrative: Optional[str], styles: PdfStyles) -> tuple:
    """Builds the AI narrative PDF section, converting markdown bold to PDF markup.

    Splits the narrative on blank lines so each block renders as its own paragraph.

    Args:
        narrative (Optional[str]): health narrative text from the agent, may be None.
        styles (PdfStyles): named paragraph styles.

    Returns:
        story (tuple): reportlab flowables, empty when the narrative is blank.
    """
    if not narrative or not narrative.strip():
        return ()
    blocks = [block.strip() for block in re.split(r"\n\s*\n", narrative.strip()) if block.strip()]
    paragraphs = tuple(Paragraph(_markdown_to_pdf_markup(block), styles.body) for block in blocks)
    return (Paragraph("AI Health Narrative", styles.section),) + paragraphs + (Spacer(1, 0.4 * cm),)


def to_pdf(report: AnalysisReport, narrative: Optional[str] = None, active_filters: Optional[dict] = None) -> bytes:
    """Serializes an AnalysisReport as a formatted PDF document.

    Args:
        report (AnalysisReport): filtered analysis report to export.
        narrative (Optional[str]): AI health narrative to embed below the highlights.
            None or blank omits the narrative section.
        active_filters (Optional[dict]): active filter selections used to describe the
            highlighted summary. None omits the filter line.

    Returns:
        pdf_bytes (bytes): the rendered PDF document.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    styles = _build_pdf_styles()

    sections = (
        ("Language Distribution", ("Language", "Count"), report.language_distribution),
        ("Project Type", ("Type", "Count"), report.project_type_distribution),
        ("Contribution Nature", ("Nature", "Count"), report.contribution_nature_distribution),
        ("Description Clarity", ("Clarity", "Count"), report.clarity_distribution),
        ("Top Authors", ("Author", "Comments"), report.author_activity),
        ("Mean Body Length by Language", ("Language", "Length"), report.mean_body_length_by_language),
        ("Mean Word Count by Language", ("Language", "Words"), report.mean_word_count_by_language),
        ("Clarity by Project Type", ("Type", "Clarity", "Count"), nested_dist_to_rows(report.clarity_by_project_type)),
        ("Clarity by Nature", ("Nature", "Clarity", "Count"), nested_dist_to_rows(report.clarity_by_nature)),
    )

    mean_body = f"{report.mean_body_length:.1f} chars" if report.mean_body_length is not None else "N/A"
    mean_words = f"{report.mean_word_count:.1f} words" if report.mean_word_count is not None else "N/A"

    header_story = (
        Paragraph("LoupeAI — Analysis Report", styles.title),
        Paragraph(
            f"Total records analysed: <b>{report.total_records}</b> &nbsp;&nbsp;|&nbsp;&nbsp; Mean body length: <b>{mean_body}</b> &nbsp;&nbsp;|&nbsp;&nbsp; Mean word count: <b>{mean_words}</b>",
            styles.subtitle,
        ),
        Spacer(1, 0.3 * cm),
    )

    highlights_story = _highlights_story(report=report, active_filters=active_filters, styles=styles)
    narrative_story = _narrative_story(narrative=narrative, styles=styles)

    section_elements = tuple(
        chain.from_iterable(
            (Paragraph(title, styles.section), _build_pdf_table(header=header, rows=dist), Spacer(1, 0.4 * cm))
            for title, header, dist in sections
            if dist
        )
    )

    doc.build(list(header_story + highlights_story + narrative_story + section_elements))
    return buffer.getvalue()
