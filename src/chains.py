"""LCEL Chains: basic prompting, structured Pydantic output, and parallel/sequential pipelines."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableParallel
from pydantic import BaseModel, Field


class TopicAnalysis(BaseModel):
    """Structured analysis produced by an LLM chain."""

    summary: str = Field(description="A concise 2-3 sentence summary of the topic or text.")
    key_points: list[str] = Field(description="3 to 5 bullet-point takeaways.")
    complexity_level: str = Field(description="One of: beginner, intermediate, advanced.")
    suggested_questions: list[str] = Field(description="2 follow-up questions worth exploring.")


def build_chat_chain(
    llm: BaseChatModel,
    system_prompt: str = "You are a helpful, concise AI assistant.",
) -> Runnable[dict[str, Any], str]:
    """Build a standard LCEL prompt -> LLM -> string chain."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )
    return prompt | llm | StrOutputParser()


def build_parallel_analysis_chain(llm: BaseChatModel) -> Runnable[dict[str, Any], dict[str, str]]:
    """Run three independent LCEL branches in parallel and combine their outputs."""
    summary_chain = (
        ChatPromptTemplate.from_template(
            "Summarize the following text in 2 concise sentences:\n\n{text}"
        )
        | llm
        | StrOutputParser()
    )
    takeaways_chain = (
        ChatPromptTemplate.from_template(
            "List 3 key takeaways as short bullet points from:\n\n{text}"
        )
        | llm
        | StrOutputParser()
    )
    questions_chain = (
        ChatPromptTemplate.from_template(
            "Suggest 2 insightful follow-up questions about:\n\n{text}"
        )
        | llm
        | StrOutputParser()
    )

    return RunnableParallel(
        summary=summary_chain,
        takeaways=takeaways_chain,
        follow_up_questions=questions_chain,
    )


def build_structured_chain(llm: BaseChatModel) -> Runnable[dict[str, Any], TopicAnalysis]:
    """Build a chain that returns a validated TopicAnalysis Pydantic model."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Analyze the user's text and return a structured TopicAnalysis.",
            ),
            ("human", "{text}"),
        ]
    )
    structured_llm = llm.with_structured_output(TopicAnalysis)
    return prompt | structured_llm
