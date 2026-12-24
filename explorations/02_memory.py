"""Exploration 02: Persistent Conversational Memory with SQLite."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm_factory import ProviderConfig, ProviderName, create_chat_model
from src.memory import build_conversational_chain, clear_session_history


def main() -> None:
    provider: ProviderName = os.getenv("DEFAULT_PROVIDER", "gemini")  # type: ignore[assignment]
    llm = create_chat_model(ProviderConfig(provider=provider, temperature=0.2))

    session_id = "exploration-demo"
    clear_session_history(session_id)

    chain = build_conversational_chain(llm, max_turns=5)
    config = {"configurable": {"session_id": session_id}}

    print("Turn 1:", chain.invoke({"input": "Hi! My favorite language is Python."}, config=config))
    print("Turn 2:", chain.invoke({"input": "What is my favorite language?"}, config=config))


if __name__ == "__main__":
    main()
