"""
Streamlit GUI application.

This module is the SIDE EFFECTS layer for the graphical user interface (GUI).

Responsibilities:

- Handle user interaction (file upload, buttons, layout)
- Display information to the user

Important:
- Do not implement pure pipeline logic here
- DO NOT perform data processing (no map, filter, reduce, etc.)
- This module should only orchestrate calls to the core/pipeline layers
"""

import streamlit as st

from src.effects.agent import analyze_health
from src.effects.agent.client import GROQ_MODEL_ID, PROVIDERS, fetch_model_options
from src.gui.charts import render_charts
from src.gui.filters import render_filter_controls
from src.gui.qa import render_qa_section
from src.gui.results import render_export_buttons, render_health_narrative, render_results_section, render_summary_cards
from src.gui.upload import render_upload_section


@st.cache_data(show_spinner=False)
def _cached_model_options(provider_id: str) -> dict[str, str]:
    """Returns model options for the given provider, cached per provider_id.

    Args:
        provider_id (str): Provider identifier, e.g. 'groq'.

    Returns:
        model_options (dict[str, str]): Mapping of model ID to display name.
    """
    return fetch_model_options(provider_id)


def render_sidebar():
    st.set_page_config(page_title="LoupeAI", layout="wide")
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #d9f0ff 0%, #b9b5ff 100%);
        }
        [data-testid="stSidebar"] .stAlert {
            background-color: #ffffff;
            border: none;
            border-radius: 12px;
            color: #0B2A38;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        .stTabs [data-baseweb="tab"] {
            font-weight: 600;
            padding: 12px 32px;
            border-radius: 8px 8px 0 0;
        }
        .stTabs [data-baseweb="tab"] p {
            font-size: 1.4rem !important;
            font-weight: 600 !important;
        }
        .stCheckbox label p {
            font-size: 1rem !important;
            font-weight: 500 !important;
        }
        [data-testid="stSelectbox"] > label,
        [data-testid="stSlider"] > label,
        [data-testid="stSelectbox"] > label p,
        [data-testid="stSlider"] > label p {
            font-size: 1.2rem !important;
            font-weight: 600 !important;
        }
        div[data-testid="stRadio"] > label {
            display: none;
        }
        div[data-testid="stRadio"] > div {
            gap: 0 !important;
        }
        div[data-testid="stRadio"] > div > label {
            display: inline-flex;
            align-items: center;
            padding: 10px 28px;
            border-bottom: 3px solid transparent;
            cursor: pointer;
            color: #888;
        }
        div[data-testid="stRadio"] > div > label p {
            font-size: 1.1rem !important;
            font-weight: 600;
            color: inherit;
        }
        div[data-testid="stRadio"] > div > label:has(input:checked) {
            border-bottom: 3px solid #3B82F6;
            color: #000;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.image("assets/logo.png", width=250)
        st.divider()
        st.subheader("About")
        st.info(
            "LoupeAI analyses comment patterns, description clarity, and contribution nature on GitHub pull requests."
        )

        analyze_all = st.checkbox("Analyze all records", value=False)
        st.session_state["current_limit"] = (
            None if analyze_all else st.number_input("Max records", min_value=1, value=100, step=1)
        )
        limit = st.session_state["current_limit"]

        provider_ids = [pid for pid, _ in PROVIDERS]
        selected_provider = st.selectbox(
            "Provider",
            provider_ids,
            format_func=lambda pid: dict(PROVIDERS)[pid],
            key="selected_provider",
        )
        model_options = _cached_model_options(selected_provider)
        model_ids = list(model_options.keys())
        default_model_index = model_ids.index(GROQ_MODEL_ID) if GROQ_MODEL_ID in model_ids else 0
        selected_model = st.selectbox(
            "LLM model",
            model_ids,
            index=default_model_index,
            format_func=lambda mid: model_options[mid],
            key="selected_model",
        )

    if "last_filters" not in st.session_state:
        st.session_state["last_filters"] = {
            "project_type": None,
            "contribution_nature": None,
            "clarity": None,
            "language": None,
            "min_body_length": 0,
        }

    if "_pending_tab" in st.session_state:
        st.session_state["active_tab"] = st.session_state.pop("_pending_tab")

    _title_slot = st.empty()
    active_tab = st.radio(
        "Navigation",
        ["Dataset", "Results", "Ask AI", "Export"],
        horizontal=True,
        key="active_tab",
        label_visibility="collapsed",
    )

    _titles = {"Dataset": "Overview", "Results": "Results", "Ask AI": "Ask AI", "Export": "Export"}
    _title_slot.title(_titles[active_tab])

    dataset_paths = st.session_state.get("dataset_paths", [])

    if active_tab == "Dataset":
        render_upload_section()
        render_results_section(
            dataset_paths=dataset_paths,
            limit=limit,
            filter_params=st.session_state.get("last_filters", {}),
            model_id=st.session_state.get("selected_model") or GROQ_MODEL_ID,
        )

    elif active_tab == "Results":
        if "report" in st.session_state:
            if st.button("↺  New analysis", use_container_width=False):
                st.session_state.pop("report", None)
                st.session_state.pop("original_report", None)
                st.session_state.pop("analysis_success", None)
                st.session_state.pop("health_narrative", None)
                st.session_state.pop("qa_messages", None)
                st.session_state["_pending_tab"] = "Dataset"
                st.rerun()

        render_filter_controls()
        st.divider()

        if "report" in st.session_state:
            report = st.session_state["report"]
            render_summary_cards(report)
            st.divider()
            render_charts(report)
            st.divider()
            st.subheader("Health Narrative")
            if st.session_state.get("health_narrative"):
                render_health_narrative(report, st.session_state["health_narrative"])
                if st.button("↺  Regenerate narrative"):
                    st.session_state.pop("health_narrative", None)
                    st.rerun()
            else:
                if st.button("Generate health narrative", type="primary"):
                    with st.spinner("Analyzing review culture patterns…"):
                        narrative = analyze_health(report=report)
                        st.session_state["health_narrative"] = narrative
                    st.rerun()
        else:
            st.info("Run an analysis to see results.")

    elif active_tab == "Ask AI":
        if "report" in st.session_state:
            render_qa_section(st.session_state["report"])
        else:
            st.info("Run an analysis to ask questions about it.")

    elif active_tab == "Export":
        if "report" in st.session_state:
            render_export_buttons(st.session_state["report"])
        else:
            st.info("Run an analysis to see results.")


def main():
    render_sidebar()


if __name__ == "__main__":
    main()
