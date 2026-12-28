"""Health analysis agent — synthesizes review culture patterns from an AnalysisReport.

Problem: raw distributions don't tell a story. A 40 % change-request rate means
something different in a library vs. a devops tool.
Approach: an Agno agent with tool access to the report observes → queries → concludes
before producing a narrative. It is not labeling; it is reasoning.
Key decision: tools are Python-pure closures — no I/O inside the tools themselves.
"""

import logging

from src.core.types import AnalysisReport
from src.effects.agent.classifiers import get_active_model
from src.effects.agent.client import build_agent
from src.effects.agent.health_tools import make_health_tools

logger = logging.getLogger(__name__)

_DESCRIPTION = (
    "You are a code review culture analyst. You receive a summary of a GitHub pull "
    "request comment dataset and tools to investigate patterns."
)

# Agno renders this list inside an <instructions> block; it must stay a list, not a tuple.
_INSTRUCTIONS = [
    "Call query_comment_type_distribution with min_count=0 to see the global comment type breakdown.",
    "Call compare_review_culture on at least two project types that appear in the data.",
    "Call find_outlier_project_types with metric='mean_body_length' and threshold=1.0 to flag unusual types.",
    "Write a concise narrative (3-5 paragraphs) describing the review culture patterns you found.",
]

_EXPECTED_OUTPUT = (
    "A concise narrative of 3-5 paragraphs describing the review culture patterns, "
    "referencing actual values from the tool results rather than general observations."
)


def _tools_used(result: object) -> tuple[str, ...]:
    """Extracts the names of the tools the agent actually executed during the run.

    Args:
        result (object): RunOutput from Agent.run; its `tools` attribute lists the
            executed tool calls, or is None when the agent called no tool.

    Returns:
        tool_names (tuple[str, ...]): executed tool names, empty when none ran.
    """
    executed = getattr(result, "tools", None) or ()
    return tuple(call.tool_name for call in executed)


def _health_prompt(report: AnalysisReport) -> str:
    """Builds the user-facing prompt summarising the report for the agent.

    Args:
        report (AnalysisReport): aggregated pipeline output.

    Returns:
        prompt (str): formatted prompt string.
    """
    type_dist = ", ".join(f"{label}: {count}" for label, count in report.project_type_distribution)
    return (
        f"Dataset: {report.total_records} PR comments.\n"
        f"Project type breakdown: {type_dist or 'unavailable'}.\n"
        f"Use your tools to investigate and then write the health narrative."
    )


def analyze_health(report: AnalysisReport) -> str:
    """Runs the health analysis agent and returns a narrative string.

    The agent uses tools to investigate comment type distributions and review
    culture patterns before producing the narrative. This is a side effect — it
    calls the LLM and should not be called in hot loops. Logs a warning when the
    agent produced a narrative without calling any tool, since such a narrative
    is not grounded in the report data.

    Args:
        report (AnalysisReport): aggregated pipeline output.

    Returns:
        narrative (str): health analysis narrative produced by the agent.
    """
    tools = make_health_tools(report=report)
    provider_id, model_id = get_active_model()
    agent = build_agent(
        provider_id=provider_id,
        model_id=model_id,
        tools=tools,
        description=_DESCRIPTION,
        instructions=_INSTRUCTIONS,
        expected_output=_EXPECTED_OUTPUT,
    )
    logger.debug("Running health analysis agent on report with %d records", report.total_records)
    result = agent.run(input=_health_prompt(report=report))

    tool_names = _tools_used(result)
    if not tool_names:
        logger.warning(
            "Health agent returned a narrative without calling any tool — "
            "the narrative may be ungrounded in the report data."
        )
    else:
        logger.debug("Health agent used tools: %s", ", ".join(tool_names))

    content = result.content or ""
    if isinstance(content, list):
        content = " ".join(str(part) for part in content)
    logger.debug("Health analysis complete (%d chars)", len(content))
    return content
