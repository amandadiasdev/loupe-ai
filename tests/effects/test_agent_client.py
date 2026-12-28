"""Tests for src/effects/agent/client.py.

Covers two scenarios:
- Unit test: build_agent raises ValueError when GROQ_API_KEY is absent.
- Smoke test: build_agent returns a working Agent that can respond to a prompt.
  Skipped automatically when GROQ_API_KEY is not set (e.g. in CI).
"""

import os

import pytest
from dotenv import load_dotenv

load_dotenv()

from src.effects.agent.client import build_agent


def test_build_agent_raises_when_key_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_agent must raise ValueError when GROQ_API_KEY is not set.

    Args:
        monkeypatch (pytest.MonkeyPatch): pytest fixture for patching env vars.

    Returns: None
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        build_agent()


@pytest.mark.skipif(os.getenv("GROQ_API_KEY") is None, reason="GROQ_API_KEY not set")
def test_build_agent_runs_prompt() -> None:
    """build_agent returns an Agent that responds to a simple prompt.

    Args: none

    Returns: None
    """
    agent = build_agent()
    response = agent.run(input="Reply with the word: pong")

    response_text = response.content.strip()
    assert isinstance(response_text, str)
    assert len(response_text) > 0
