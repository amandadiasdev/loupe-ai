"""Report Q&A — answers free-form questions about an AnalysisReport.

Problem: users want to ask questions about the analysis ("which project type has
the clearest descriptions?") instead of reading every chart by hand.
Approach: serialize the already-aggregated report into the prompt (context-stuffing)
and let the model answer from that text. Because it does not rely on tool calling,
it works on any chat model, including ones without function-calling support. The model
only reads numbers the functional pipeline already computed — it never processes raw
records, so it stays within the LLM-classifies-only rule.
Key decision: answers are memoized per (report, question, history) so the same turn is
never sent to the LLM twice; the cache clears on a model switch via runtime.
"""

import logging
from functools import lru_cache

from src.core.constants import CLARITY_LEVELS, COMMENT_TYPES, CONTRIBUTION_NATURES, PROJECT_TYPES
from src.core.types import AnalysisReport
from src.effects.agent.classifiers import get_active_model
from src.effects.agent.client import build_agent
from src.effects.agent.qa_context import render_report_context
from src.effects.agent.runtime import register_cache_clearer

logger = logging.getLogger(__name__)

# Definitions mirror the wording the classifiers use; labels themselves come from constants,
# so this never becomes a parallel label set — a label with no entry just renders as its name.
_LABEL_DEFINITIONS = {
    "library": "reusable code imported by other projects",
    "application": "an end-user application",
    "tool": "a utility or CLI used by developers",
    "framework": "scaffolding others build applications on",
    "data": "datasets, data pipelines, or analytics",
    "devops": "infrastructure, CI/CD, or deployment",
    "bug fix": "fixes incorrect behavior",
    "feature": "adds new functionality",
    "documentation": "changes docs or comments only",
    "refactoring": "restructures code without changing behavior",
    "test": "adds or changes tests",
    "insufficient": "missing, a one-liner, or uninformative",
    "basic": "minimal explanation, missing context or motivation",
    "good": "clear explanation of what and why, with minor gaps",
    "excellent": "detailed explanation with context, motivation, and impact",
    "approval": "approves the change (LGTM / looks good)",
    "change-request": "asks for changes",
    "question": "asks something",
    "nitpick": "a minor style or cosmetic remark",
    "discussion": "open-ended discussion",
    "other": "none of the categories above",
}


def _label_line(label: str) -> str:
    """Renders one label with its definition, or just the label when none is defined.

    Args:
        label (str): a taxonomy label, e.g. 'nitpick'.

    Returns:
        line (str): 'label = definition', or just 'label'.
    """
    definition = _LABEL_DEFINITIONS.get(label)
    return f"{label} = {definition}" if definition else label


def _glossary_block(title: str, labels: frozenset[str]) -> str:
    """Renders one taxonomy as a single labelled line for the system prompt.

    Args:
        title (str): human-readable taxonomy name, e.g. 'Comment type'.
        labels (frozenset[str]): canonical label set from constants.

    Returns:
        block (str): e.g. 'Comment type: approval = ...; nitpick = ...'.
    """
    items = "; ".join(_label_line(label) for label in sorted(labels))
    return f"{title}: {items}."


_GLOSSARY = "\n".join(
    (
        _glossary_block("Project type", PROJECT_TYPES),
        _glossary_block("Contribution nature", CONTRIBUTION_NATURES),
        _glossary_block("Description clarity", CLARITY_LEVELS),
        _glossary_block("Comment type", COMMENT_TYPES),
    )
)

_DESCRIPTION = (
    "You are a data analyst answering questions about an already-analyzed GitHub "
    "pull request comment dataset. You are given the aggregated report as text — you "
    "cannot see individual comments, only the aggregated metrics provided.\n\n"
    "Label glossary — use it to map a user's wording to the right metric:\n"
    f"{_GLOSSARY}"
)

# Agno renders this list inside an <instructions> block; it must stay a list, not a tuple.
_INSTRUCTIONS = [
    "Answer using only the numbers in the aggregated report provided with the question.",
    "Use the conversation so far to resolve follow-up questions (e.g. 'and the lowest?').",
    "Answer in 1-3 sentences and cite the actual values from the report.",
    "If the report does not contain the data needed to answer, say so plainly and name the "
    "closest data that is available. Never invent numbers.",
]

_EXPECTED_OUTPUT = (
    "A short, direct answer of 1-3 sentences grounded in actual values from the report, "
    "or a clear statement that the report does not contain the requested data."
)

_LRU_CACHE_MAX_SIZE = 256


def _coerce_content(content: object) -> str:
    """Collapses Agno response content into a single string.

    Args:
        content (object): raw .content from an Agno RunOutput.

    Returns:
        text (str): content as a single string ('' when None or empty).
    """
    if isinstance(content, list):
        return " ".join(str(part) for part in content)
    return content or ""


def _format_history(history: tuple[tuple[str, str], ...]) -> str:
    """Renders prior conversation turns as context so follow-up questions resolve.

    Args:
        history (tuple[tuple[str, str], ...]): prior (role, content) turns, oldest first.

    Returns:
        context (str): a 'Conversation so far' block, or '' when there is no history.
    """
    if not history:
        return ""
    turns = "\n".join(f"{role.capitalize()}: {content}" for role, content in history)
    return f"Conversation so far:\n{turns}\n\n"


@lru_cache(maxsize=_LRU_CACHE_MAX_SIZE)
def answer_question(report: AnalysisReport, question: str, history: tuple[tuple[str, str], ...] = ()) -> str:
    """Answers a free-form question by placing the aggregated report in the prompt.

    This is a side effect — it calls the LLM and should not be called in hot loops.
    Memoized per (report, question, history) so an identical turn is never re-sent; the
    history must be a tuple of (role, content) pairs to keep the call hashable for the cache.

    Args:
        report (AnalysisReport): aggregated pipeline output to query.
        question (str): the user's natural-language question.
        history (tuple[tuple[str, str], ...]): prior (role, content) turns for follow-up context.

    Returns:
        answer (str): the model's answer, grounded in the report data.
    """
    provider_id, model_id = get_active_model()
    agent = build_agent(
        provider_id=provider_id,
        model_id=model_id,
        description=_DESCRIPTION,
        instructions=_INSTRUCTIONS,
        expected_output=_EXPECTED_OUTPUT,
    )
    report_context = render_report_context(report=report)
    agent_input = f"{_format_history(history)}Aggregated report:\n{report_context}\n\nCurrent question: {question}"
    logger.debug("Q&A answering %r (history turns: %d)", question, len(history))
    result = agent.run(input=agent_input)
    return _coerce_content(result.content)


register_cache_clearer(answer_question.cache_clear)
