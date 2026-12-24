"""Persistent conversational memory using SQLite and RunnableWithMessageHistory."""

from __future__ import annotations

import os
from pathlib import Path

from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable
from langchain_core.runnables.history import RunnableWithMessageHistory

DEFAULT_DB_PATH = os.getenv("CHAT_HISTORY_DB", "data/chat_history.db")


def get_sqlite_history(
    session_id: str,
    db_path: str = DEFAULT_DB_PATH,
    max_messages: int | None = None,
) -> BaseChatMessageHistory:
    """Return a SQLite-backed chat message history for the given session."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection_string = f"sqlite:///{path.as_posix()}"
    history = SQLChatMessageHistory(session_id=session_id, connection=connection_string)

    if max_messages is not None and len(history.messages) > max_messages:
        # Keep the most recent messages in-memory for the current turn without deleting DB history
        trimmed = history.messages[-max_messages:]
        history._trimmed_messages = trimmed  # type: ignore[attr-defined]
    return history


def trim_history_messages(messages: list[BaseMessage], max_turns: int = 10) -> list[BaseMessage]:
    """Keep at most the last `max_turns` user/assistant pairs (2 * max_turns messages)."""
    limit = max(2, max_turns * 2)
    return messages[-limit:] if len(messages) > limit else messages


def build_conversational_chain(
    llm: BaseChatModel,
    system_prompt: str = (
        "You are a helpful AI assistant. Use the conversation history to maintain context "
        "and answer clearly and accurately."
    ),
    db_path: str = DEFAULT_DB_PATH,
    max_turns: int = 10,
) -> RunnableWithMessageHistory:
    """Build a stateful conversational chain backed by SQLite message history."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ]
    )

    core_chain: Runnable = (
        {
            "input": lambda x: x["input"],
            "history": lambda x: trim_history_messages(x.get("history", []), max_turns=max_turns),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return RunnableWithMessageHistory(
        core_chain,
        lambda session_id: get_sqlite_history(session_id=session_id, db_path=db_path),
        input_messages_key="input",
        history_messages_key="history",
    )


def clear_session_history(session_id: str, db_path: str = DEFAULT_DB_PATH) -> None:
    """Clear all stored messages for a given session ID."""
    history = get_sqlite_history(session_id=session_id, db_path=db_path)
    history.clear()
