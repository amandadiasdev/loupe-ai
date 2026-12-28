from unittest.mock import MagicMock, patch

from src.core.types import AnalysisReport
from src.effects.agent.health import analyze_health


def make_report() -> AnalysisReport:
    return AnalysisReport(
        total_records=10,
        language_distribution=(("Python", 10),),
        project_type_distribution=(("library", 5), ("tool", 5)),
        contribution_nature_distribution=(("bug fix", 10),),
        clarity_distribution=(("good", 10),),
        mean_body_length=100.0,
        author_activity=(("alice", 10),),
        comment_type_distribution=(("approval", 7), ("change-request", 3)),
        mean_body_length_by_project_type=(("library", 80.0), ("tool", 120.0)),
    )


def _tool_call(tool_name: str) -> MagicMock:
    call = MagicMock()
    call.tool_name = tool_name
    return call


def _mock_agent(narrative: str = "Health narrative.", tools: list | None = None) -> MagicMock:
    agent = MagicMock()
    used_tools = tools if tools is not None else [_tool_call("query_comment_type_distribution")]
    agent.run.return_value = MagicMock(content=narrative, tools=used_tools)
    return agent


def test_analyze_health_returns_string():
    with patch("src.effects.agent.health.build_agent", return_value=_mock_agent()):
        result = analyze_health(report=make_report())
    assert isinstance(result, str)
    assert result == "Health narrative."


def test_analyze_health_calls_build_agent_with_tools():
    from src.effects.agent.health import _DESCRIPTION, _EXPECTED_OUTPUT, _INSTRUCTIONS

    mock_agent = _mock_agent()
    with patch("src.effects.agent.health.build_agent", return_value=mock_agent) as mock_build:
        analyze_health(report=make_report())
    mock_build.assert_called_once()
    kwargs = mock_build.call_args.kwargs
    assert isinstance(kwargs.get("tools"), list)
    assert len(kwargs["tools"]) == 3
    assert kwargs.get("description") == _DESCRIPTION
    assert kwargs.get("instructions") == _INSTRUCTIONS
    assert kwargs.get("expected_output") == _EXPECTED_OUTPUT


def test_analyze_health_uses_active_model():
    mock_agent = _mock_agent()
    with (
        patch("src.effects.agent.health.build_agent", return_value=mock_agent) as mock_build,
        patch("src.effects.agent.health.get_active_model", return_value=("google", "gemini-2.5-flash")),
    ):
        analyze_health(report=make_report())
    kwargs = mock_build.call_args.kwargs
    assert kwargs.get("provider_id") == "google"
    assert kwargs.get("model_id") == "gemini-2.5-flash"


def test_analyze_health_calls_agent_run_once():
    mock_agent = _mock_agent()
    with patch("src.effects.agent.health.build_agent", return_value=mock_agent):
        analyze_health(report=make_report())
    mock_agent.run.assert_called_once()


def test_analyze_health_joins_list_content():
    agent = MagicMock()
    agent.run.return_value = MagicMock(content=["Part one.", "Part two."], tools=[_tool_call("compare_review_culture")])
    with patch("src.effects.agent.health.build_agent", return_value=agent):
        result = analyze_health(report=make_report())
    assert result == "Part one. Part two."


def test_analyze_health_handles_none_content():
    agent = MagicMock()
    agent.run.return_value = MagicMock(content=None, tools=[_tool_call("compare_review_culture")])
    with patch("src.effects.agent.health.build_agent", return_value=agent):
        result = analyze_health(report=make_report())
    assert result == ""


def test_analyze_health_warns_when_no_tools_used(caplog):
    agent = MagicMock()
    agent.run.return_value = MagicMock(content="Ungrounded narrative.", tools=[])
    with patch("src.effects.agent.health.build_agent", return_value=agent):
        with caplog.at_level("WARNING", logger="src.effects.agent.health"):
            result = analyze_health(report=make_report())
    assert result == "Ungrounded narrative."
    assert any("without calling any tool" in message for message in caplog.messages)


def test_analyze_health_no_warning_when_tools_used(caplog):
    mock_agent = _mock_agent(tools=[_tool_call("query_comment_type_distribution")])
    with patch("src.effects.agent.health.build_agent", return_value=mock_agent):
        with caplog.at_level("WARNING", logger="src.effects.agent.health"):
            analyze_health(report=make_report())
    assert not any("without calling any tool" in message for message in caplog.messages)
