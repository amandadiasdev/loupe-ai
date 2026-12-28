from unittest.mock import MagicMock, patch

from src.core.types import AnalysisReport
from src.effects.agent.qa import (
    _coerce_content,
    _format_history,
    _glossary_block,
    _label_line,
    answer_question,
)


def make_report() -> AnalysisReport:
    return AnalysisReport(
        total_records=10,
        language_distribution=(("Python", 10),),
        project_type_distribution=(("library", 5), ("tool", 5)),
        contribution_nature_distribution=(("bug fix", 10),),
        clarity_distribution=(("good", 10),),
        mean_body_length=100.0,
        author_activity=(("alice", 10),),
        comment_type_distribution=(("approval", 7), ("question", 3)),
    )


def _mock_agent(content="An answer.") -> MagicMock:
    agent = MagicMock()
    agent.run.return_value = MagicMock(content=content)
    return agent


def test_coerce_content_joins_list():
    assert _coerce_content(["Part one.", "Part two."]) == "Part one. Part two."


def test_coerce_content_none_returns_empty_string():
    assert _coerce_content(None) == ""


def test_coerce_content_passes_string_through():
    assert _coerce_content("plain") == "plain"


def test_format_history_empty_returns_empty_string():
    assert _format_history(()) == ""


def test_format_history_renders_turns_with_capitalized_roles():
    context = _format_history((("user", "Hi"), ("assistant", "Hello")))
    assert "Conversation so far:" in context
    assert "User: Hi" in context
    assert "Assistant: Hello" in context


def test_label_line_defined_label_includes_definition():
    assert _label_line("nitpick") == "nitpick = a minor style or cosmetic remark"


def test_label_line_undefined_label_returns_bare_label():
    assert _label_line("totally-unknown-label") == "totally-unknown-label"


def test_glossary_block_renders_sorted_labelled_line():
    block = _glossary_block(title="Demo", labels=frozenset({"feature", "bug fix"}))
    assert block.startswith("Demo: ")
    assert block.index("bug fix") < block.index("feature")
    assert block.endswith(".")


def test_answer_question_returns_agent_content():
    answer_question.cache_clear()
    with patch("src.effects.agent.qa.build_agent", return_value=_mock_agent("An answer.")):
        result = answer_question(report=make_report(), question="What is the top comment type?")
    assert result == "An answer."


def test_answer_question_builds_agent_without_tools():
    answer_question.cache_clear()
    from src.effects.agent.qa import _DESCRIPTION, _EXPECTED_OUTPUT, _INSTRUCTIONS

    with patch("src.effects.agent.qa.build_agent", return_value=_mock_agent()) as mock_build:
        answer_question(report=make_report(), question="Which language has longer comments?")
    kwargs = mock_build.call_args.kwargs
    assert "tools" not in kwargs
    assert kwargs.get("description") == _DESCRIPTION
    assert kwargs.get("instructions") == _INSTRUCTIONS
    assert kwargs.get("expected_output") == _EXPECTED_OUTPUT


def test_answer_question_stuffs_report_into_prompt():
    answer_question.cache_clear()
    agent = _mock_agent()
    with patch("src.effects.agent.qa.build_agent", return_value=agent):
        answer_question(report=make_report(), question="What is the most common comment type?")
    agent_input = agent.run.call_args.kwargs["input"]
    assert "Aggregated report:" in agent_input
    assert "Comment type: approval: 7, question: 3" in agent_input
    assert "Current question: What is the most common comment type?" in agent_input


def test_answer_question_includes_history_in_prompt():
    answer_question.cache_clear()
    agent = _mock_agent()
    history = (("user", "What is the top language?"), ("assistant", "Python."))
    with patch("src.effects.agent.qa.build_agent", return_value=agent):
        answer_question(report=make_report(), question="And the lowest?", history=history)
    agent_input = agent.run.call_args.kwargs["input"]
    assert "Conversation so far:" in agent_input
    assert "User: What is the top language?" in agent_input


def test_answer_question_uses_active_model():
    answer_question.cache_clear()
    with (
        patch("src.effects.agent.qa.build_agent", return_value=_mock_agent()) as mock_build,
        patch("src.effects.agent.qa.get_active_model", return_value=("google", "gemini-2.5-flash")),
    ):
        answer_question(report=make_report(), question="What is the most common project type?")
    kwargs = mock_build.call_args.kwargs
    assert kwargs.get("provider_id") == "google"
    assert kwargs.get("model_id") == "gemini-2.5-flash"


def test_answer_question_memoizes_identical_question():
    answer_question.cache_clear()
    report = make_report()
    with patch("src.effects.agent.qa.build_agent", return_value=_mock_agent()) as mock_build:
        answer_question(report=report, question="Repeated question?")
        answer_question(report=report, question="Repeated question?")
    mock_build.assert_called_once()
