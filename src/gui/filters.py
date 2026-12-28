"""
Filter controls for the LoupeAI Streamlit GUI.

Renders sidebar filter widgets and converts their values into pipeline-ready params.
"""

from typing import Optional

import streamlit as st

from src.core.constants import CLARITY_LEVELS, CONTRIBUTION_NATURES, EXTENSION_TO_LANGUAGE, PROJECT_TYPES
from src.core.filters import filter_report


def _none_if_all(value: str | int) -> Optional[str | int]:
    """Converts the sentinel 'All' (or empty string) to None for pipeline use.

    Args:
        value (str): Value selected in a Streamlit selectbox.

    Returns:
        result (Optional[str]): None if value is 'All' or empty; otherwise value unchanged.
    """
    if value in ("All", ""):
        return None
    return value


def _build_filter_params(
    project_type: str,
    contribution_nature: str,
    clarity: str,
    language: str = "All",
    min_body_length: int = 0,
) -> dict[str, Optional[str]]:
    """Converts sidebar selectbox values into a dict ready to unpack into run_pipeline.

    Args:
        project_type (str): Selected project type label (may be 'All').
        contribution_nature (str): Selected contribution nature label (may be 'All').
        clarity (str): Selected description clarity label (may be 'All').
        language (str): Selected language label (may be 'All').
        min_body_length (int): Minimum body length filter value.

    Returns:
        params (dict[str, Optional[str]]): Filter params with None when 'All' is selected.
    """
    return {
        "project_type": _none_if_all(project_type),
        "contribution_nature": _none_if_all(contribution_nature),
        "clarity": _none_if_all(clarity),
        "language": _none_if_all(language),
        "min_body_length": min_body_length,
    }


def render_filter_controls() -> dict[str, Optional[str | int]]:
    """Renders filter widgets in the sidebar with a 2+2 column layout and an Apply button.

    Fetches valid values from PROJECT_TYPES, CONTRIBUTION_NATURES, CLARITY_LEVELS in
    src/core/constants.py and prepends 'All' to each list. Filters are only applied
    when the user clicks the Apply filters button.

    Returns:
        filter_params (dict[str, Optional[str]]): Result of _build_filter_params with
            the current selectbox selections.
    """
    st.subheader("Filters")

    _FILTER_DEFAULTS = [
        ("filter_language", "All"),
        ("filter_proj_type", "All"),
        ("filter_contrib_nature", "All"),
        ("filter_clarity", "All"),
        ("filter_min_body", 0),
    ]
    for key, default in _FILTER_DEFAULTS:
        if key not in st.session_state:
            st.session_state[key] = default

    if st.session_state.pop("_pending_reset_filters", False):
        for key, value in [
            ("filter_language", "All"),
            ("filter_proj_type", "All"),
            ("filter_contrib_nature", "All"),
            ("filter_clarity", "All"),
            ("filter_min_body", 0),
        ]:
            st.session_state[key] = value
        if "original_report" in st.session_state:
            st.session_state["report"] = st.session_state["original_report"]
        st.session_state["last_filters"] = _build_filter_params("All", "All", "All")

    original_report = st.session_state.get("original_report")
    available_languages = (
        [lang for lang, _ in original_report.by_repo_language]
        if original_report is not None and original_report.by_repo_language
        else sorted(set(EXTENSION_TO_LANGUAGE.values()))
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        lang = st.selectbox("Language", ["All"] + available_languages, key="filter_language")
    with col2:
        project_types = st.selectbox("Project type", ["All", *PROJECT_TYPES], key="filter_proj_type")
    with col3:
        contribution_nature = st.selectbox(
            "Contribution nature", ["All", *CONTRIBUTION_NATURES], key="filter_contrib_nature"
        )

    col4, col5 = st.columns([1, 2])
    with col4:
        clarity = st.selectbox("Description clarity", ["All", *CLARITY_LEVELS], key="filter_clarity")
    with col5:
        min_len = st.slider("Min body length", 0, 500, key="filter_min_body")

    col_apply, col_reset = st.columns(2)
    apply_clicked = col_apply.button("Apply filters", use_container_width=True, type="primary")
    reset_clicked = col_reset.button("Reset filters", use_container_width=True)

    if reset_clicked:
        st.session_state["_pending_reset_filters"] = True
        st.rerun()

    params = _build_filter_params(project_types, contribution_nature, clarity, language=lang, min_body_length=min_len)

    if apply_clicked and "original_report" in st.session_state:
        st.session_state["report"] = filter_report(
            st.session_state["original_report"],
            project_type=params["project_type"],
            contribution_nature=params["contribution_nature"],
            clarity=params["clarity"],
            language=params["language"],
        )
        st.session_state["last_filters"] = params
        st.rerun()

    return params
