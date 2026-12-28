"""
Chart rendering for the LoupeAI Streamlit GUI.

All Plotly figure builders and distribution chart renderers live here.
"""

import plotly.graph_objects as go
import streamlit as st

_CHART_COLORS = ("#3dccc7", "#ffa3a5", "#0081a7", "#f2c078", "#7ebc89", "#e2692d")

# Interactive hover (staticPlot=False) but no zoom or mode bar.
# fixedrange on axes prevents zoom/pan while keeping hover tooltips.
_CHART_CONFIG = {"displayModeBar": False, "scrollZoom": False}

_LEGEND_H = dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5)

_BASE_LAYOUT = dict(
    plot_bgcolor="white",
    paper_bgcolor="white",
    xaxis=dict(fixedrange=True),
    yaxis=dict(showgrid=True, gridcolor="#eeeeee", fixedrange=True),
)

_BORDER_CSS = """
<style>
div[data-testid="stPlotlyChart"] > div {
    border: 1.5px solid #b8b8b8;
    border-radius: 8px;
    overflow: hidden;
}
</style>
"""


def _pie(labels: list[str], values: list[int]) -> go.Figure:
    """Creates a pie chart with the project color palette.

    Args:
        labels (list[str]): Slice labels.
        values (list[int]): Slice values.

    Returns:
        fig (go.Figure): Plotly figure ready for st.plotly_chart.
    """
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            marker_colors=list(_CHART_COLORS),
            texttemplate="%{label}: %{value}",
            textposition="outside",
            hovertemplate="%{label}: %{value}<extra></extra>",
        )
    )
    fig.update_layout(
        legend=_LEGEND_H,
        margin=dict(t=20, b=80, l=20, r=20),
        paper_bgcolor="white",
    )
    return fig


def _vbar(labels: list[str], values: list[int | float], value_fmt: str = "{}") -> go.Figure:
    """Creates a vertical bar chart with values on top and hover tooltips.

    Args:
        labels (list[str]): Bar labels on the x axis.
        values (list[int | float]): Bar heights.
        value_fmt (str): Format string applied to each value for the text label.

    Returns:
        fig (go.Figure): Plotly figure ready for st.plotly_chart.
    """
    colors = [_CHART_COLORS[i % len(_CHART_COLORS)] for i in range(len(labels))]
    text = [value_fmt.format(v) for v in values]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            text=text,
            textposition="outside",
            marker_color=colors,
            hovertemplate="%{x}: %{y}<extra></extra>",
        )
    )
    fig.update_layout(showlegend=False, margin=dict(t=40, b=60), **_BASE_LAYOUT)
    return fig


def _render_grouped_bar(
    title: str,
    data: tuple[tuple[str, tuple[tuple[str, int], ...]], ...],
) -> None:
    """Renders a grouped vertical bar chart from a nested distribution tuple.

    Args:
        title (str): Section heading displayed above the chart.
        data (tuple): Outer tuple maps group label to inner distribution of (label, count) pairs.

    Returns:
        None
    """
    if not data:
        return

    st.subheader(title)

    try:
        first_internal_item = data[0][1]

        if isinstance(first_internal_item, (tuple, list)):
            all_inner_keys = list(dict.fromkeys(k for _, inner in data for k, _ in inner))
            group_labels = [outer for outer, _ in data]
            fig = go.Figure()
            for idx, inner_key in enumerate(all_inner_keys):
                color = _CHART_COLORS[idx % len(_CHART_COLORS)]
                values = [next((int(c) for k, c in inner if k == inner_key), 0) for _, inner in data]
                fig.add_trace(
                    go.Bar(
                        name=inner_key,
                        x=group_labels,
                        y=values,
                        text=values,
                        textposition="outside",
                        marker_color=color,
                        hovertemplate="%{x} — " + inner_key + ": %{y}<extra></extra>",
                    )
                )
            fig.update_layout(barmode="group", legend=_LEGEND_H, margin=dict(t=20, b=80), **_BASE_LAYOUT)
        else:
            labels = [label for label, _ in data]
            values = [float(v) for _, v in data]
            colors = [_CHART_COLORS[i % len(_CHART_COLORS)] for i in range(len(labels))]
            fig = go.Figure(
                go.Bar(
                    x=labels,
                    y=values,
                    text=[f"{v:.1f}" for v in values],
                    textposition="outside",
                    marker_color=colors,
                    hovertemplate="%{x}: %{y:.1f}<extra></extra>",
                )
            )
            fig.update_layout(showlegend=False, margin=dict(t=20, b=60), **_BASE_LAYOUT)

        chart_key = f"chart_{title.lower().replace(' ', '_').replace('/', '_')}"
        st.plotly_chart(fig, width="stretch", config=_CHART_CONFIG, key=chart_key)

    except Exception as e:
        st.write("Raw data:", data)
        st.error(f"Could not render chart: {e}")


def _render_language_panel(
    lang: str,
    count: int,
    total_chars: float,
    avg_chars: float,
    total_words: float,
    avg_words: float,
    project_type_dist: tuple[tuple[str, int], ...],
    nature_dist: tuple[tuple[str, int], ...],
) -> None:
    """Renders body size metrics and breakdowns for a single language.

    Args:
        lang (str): Language name (used as heading).
        count (int): Number of PR comments in this language.
        total_chars (float): Total character count across all bodies.
        avg_chars (float): Average character count per body.
        total_words (float): Total word count across all bodies.
        avg_words (float): Average word count per body.
        project_type_dist (tuple): (project_type, count) pairs for this language.
        nature_dist (tuple): (contribution_nature, count) pairs for this language.

    Returns:
        None
    """
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("PR Comments", f"{count:,}")
    col2.metric("Total Chars", f"{int(total_chars):,}")
    col3.metric("Avg Chars", f"{avg_chars:.0f}")
    col4.metric("Total Words", f"{int(total_words):,}")
    col5.metric("Avg Words", f"{avg_words:.0f}")

    st.markdown("---")

    def _render_dist_col(col, title: str, dist: tuple, key: str) -> None:
        with col:
            st.subheader(title)
            if dist:
                labels, values = zip(*dist)
                st.plotly_chart(_vbar(list(labels), list(values)), width="stretch", config=_CHART_CONFIG, key=key)
            else:
                st.caption(f"No {title.lower()} data.")

    col_pt, col_nat = st.columns(2)
    _render_dist_col(col_pt, "Project Type", project_type_dist, f"body_pt_{lang}")
    _render_dist_col(col_nat, "Contribution Nature", nature_dist, f"body_nat_{lang}")


def render_charts(report) -> None:
    """Renders all distribution charts for the analysis report.

    Tab layout:
    - Overview: language table + project type pie chart
    - Contribution: contribution nature, description clarity, and comment type bar charts
    - Breakdowns: grouped bars — clarity by project type, nature, and language, plus
      contribution nature by project type and project type by contribution nature
    - Body Stats: per-language tabs with size metrics and breakdowns

    Side Effect: Draws Plotly figures and dataframes via Streamlit.

    Args:
        report (AnalysisReport): The object containing the data distributions.
    """
    if report.total_records == 0:
        st.warning("No records match the selected filters. Try adjusting your filter criteria.")
        return

    st.markdown(_BORDER_CSS, unsafe_allow_html=True)

    tab_overview, tab_contribution, tab_clarity, tab_body = st.tabs(
        ["Overview", "Contribution", "Breakdowns", "Body Stats"]
    )

    with tab_overview:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("PR Comments by Language")
            if report.language_distribution:
                data = [{"Language": lang, "PR Comments": count} for lang, count in report.language_distribution]
                st.dataframe(data, width="stretch", hide_index=True)
            else:
                st.caption("No language data available for this filter.")
        with col2:
            st.subheader("Project Types")
            if report.project_type_distribution:
                labels, values = zip(*report.project_type_distribution)
                st.plotly_chart(
                    _pie(list(labels), list(values)),
                    width="stretch",
                    config=_CHART_CONFIG,
                    key="chart_project_types",
                )
            else:
                st.caption("No project type data available.")

    with tab_contribution:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Contribution Nature")
            if report.contribution_nature_distribution:
                labels, values = zip(*report.contribution_nature_distribution)
                st.plotly_chart(
                    _vbar(list(labels), list(values)),
                    width="stretch",
                    config=_CHART_CONFIG,
                    key="chart_contribution_nature",
                )
            else:
                st.caption("No contribution nature data available.")
        with col2:
            st.subheader("Description Clarity")
            if report.clarity_distribution:
                labels, values = zip(*report.clarity_distribution)
                st.plotly_chart(
                    _vbar(list(labels), list(values)),
                    width="stretch",
                    config=_CHART_CONFIG,
                    key="chart_clarity",
                )
            else:
                st.caption("No clarity data available.")

        st.subheader("Comment Types")
        if report.comment_type_distribution:
            labels, values = zip(*report.comment_type_distribution)
            st.plotly_chart(
                _vbar(list(labels), list(values)),
                width="stretch",
                config=_CHART_CONFIG,
                key="chart_comment_types",
            )
        else:
            st.caption("No comment type data available.")

    with tab_clarity:
        _render_grouped_bar("Clarity by Project Type", report.clarity_by_project_type)
        _render_grouped_bar("Clarity by Contribution Nature", report.clarity_by_nature)
        _render_grouped_bar("Clarity by Language", report.clarity_by_language)
        _render_grouped_bar("Contribution Nature by Project Type", report.contribution_nature_by_project_type)
        _render_grouped_bar("Project Type by Contribution Nature", report.project_type_by_contribution_nature)

    with tab_body:
        languages = [lang for lang, _ in report.language_distribution]

        if not languages:
            st.caption("No body data available.")
        else:
            lang_count = dict(report.language_distribution)
            lang_total_chars = dict(report.total_body_length_by_language)
            lang_total_words = dict(report.total_word_count_by_language)
            lang_avg_chars = dict(report.mean_body_length_by_language)
            lang_avg_words = dict(report.mean_word_count_by_language)
            lang_project_type = dict(report.project_type_by_language)
            lang_nature = dict(report.contribution_nature_by_language)

            def _panel(lang: str) -> None:
                _render_language_panel(
                    lang=lang,
                    count=lang_count.get(lang, 0),
                    total_chars=lang_total_chars.get(lang, 0.0),
                    avg_chars=lang_avg_chars.get(lang, 0.0),
                    total_words=lang_total_words.get(lang, 0.0),
                    avg_words=lang_avg_words.get(lang, 0.0),
                    project_type_dist=lang_project_type.get(lang, ()),
                    nature_dist=lang_nature.get(lang, ()),
                )

            if len(languages) >= 2:
                lang_tabs = st.tabs(languages)
                for tab, lang in zip(lang_tabs, languages):
                    with tab:
                        _panel(lang)
            else:
                st.subheader(languages[0])
                _panel(languages[0])
