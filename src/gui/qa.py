"""Q&A chat section for the LoupeAI Streamlit GUI.

Renders a chat where the user asks free-form questions about the current analysis
report. The empty state mimics a chat-first assistant (Claude/Gemini): a centered
prompt with suggestion chips. Once a conversation starts, it becomes a regular chat
with a bottom-docked input. Each question is answered by the report Q&A agent, which
reads the aggregated report through read-only tools — no data processing happens here.
"""

import base64
from functools import lru_cache
from pathlib import Path

import streamlit as st

from src.effects.agent.qa import answer_question

_BOT_NAME = "Loupe"

_SUGGESTED_QUESTIONS = (
    "Which project type has the clearest descriptions?",
    "What is the most common comment type?",
    "Which language has the longest comments on average?",
)

_ROBOT_ICON_PATH = Path("assets/robot.png")


@lru_cache(maxsize=1)
def _robot_icon_html() -> str:
    """Returns an inline <img> tag for the agent icon, base64-encoded to embed in markdown.

    Reading and encoding happen once (memoized) since the asset never changes at runtime.

    Returns:
        img_tag (str): an <img> HTML tag, or '' if the asset is missing.
    """
    if not _ROBOT_ICON_PATH.is_file():
        return ""
    encoded = base64.b64encode(_ROBOT_ICON_PATH.read_bytes()).decode()
    return (
        f"<img src='data:image/png;base64,{encoded}' "
        "style='height: 1.1em; vertical-align: middle; margin-right: 0.4em'/>"
    )


def _store_answer(report, question: str) -> None:
    """Appends the user question and the agent's answer to the chat history.

    Side Effect: mutates st.session_state['qa_messages'] and calls the LLM-backed agent.

    Args:
        report (AnalysisReport): aggregated pipeline output the question is answered against.
        question (str): the user's natural-language question.
    """
    history = tuple((message["role"], message["content"]) for message in st.session_state["qa_messages"])
    st.session_state["qa_messages"].append({"role": "user", "content": question})
    answer = answer_question(report=report, question=question, history=history)
    st.session_state["qa_messages"].append({"role": "assistant", "content": answer})


def _render_empty_state(report) -> None:
    """Renders the centered, chat-first empty state with a prompt and suggestion chips.

    Side Effect: draws a heading, a centered input form, and suggestion buttons; sets a
    pending question and reruns when the user submits or clicks a chip.

    Args:
        report (AnalysisReport): aggregated pipeline output, unused here but kept for symmetry.
    """
    st.markdown("<div style='height: 14vh'></div>", unsafe_allow_html=True)
    _, center, _ = st.columns([1, 2, 1])

    with center:
        st.markdown(
            f"<h2 style='text-align: center'>{_robot_icon_html()}Ask your question</h2>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<p style='text-align: center; color: #888'>Type your question and {_BOT_NAME} answers it!</p>",
            unsafe_allow_html=True,
        )

        with st.form("qa_hero_form", clear_on_submit=True, border=False):
            typed = st.text_input("question", placeholder="Ask about the report…", label_visibility="collapsed")
            submitted = st.form_submit_button("Ask", use_container_width=True, type="primary")

        if submitted and typed:
            st.session_state["qa_pending"] = typed
            st.rerun()

        for index, suggestion in enumerate(_SUGGESTED_QUESTIONS):
            if st.button(suggestion, use_container_width=True, key=f"qa_chip_{index}"):
                st.session_state["qa_pending"] = suggestion
                st.rerun()


def _render_conversation(report) -> None:
    """Renders the active conversation with a bottom-docked chat input.

    Side Effect: draws the chat history and an input box; sets a pending question and
    reruns when the user submits.

    Args:
        report (AnalysisReport): aggregated pipeline output, unused here but kept for symmetry.
    """
    for message in st.session_state["qa_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    typed = st.chat_input("Ask about the report…")
    if typed:
        st.session_state["qa_pending"] = typed
        st.rerun()


def render_qa_section(report) -> None:
    """Renders the Q&A page: a centered empty state, or the active conversation.

    Side Effect: processes a pending question (LLM call) and draws the chat UI.

    Args:
        report (AnalysisReport): aggregated pipeline output the questions are answered against.
    """
    if "qa_messages" not in st.session_state:
        st.session_state["qa_messages"] = []

    pending = st.session_state.pop("qa_pending", None)
    if pending:
        with st.spinner("Looking through the report…"):
            _store_answer(report=report, question=pending)

    if st.session_state["qa_messages"]:
        _render_conversation(report=report)
    else:
        _render_empty_state(report=report)
