"""Chainlit UI for exploring LLMs, LangChain LCEL, Memory, Embeddings, and Custom RAG Q&A."""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from pathlib import Path
from typing import Any

import chainlit as cl
from chainlit.input_widget import Select, Slider, Switch, TextInput
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from src.chains import (
    build_chat_chain,
    build_parallel_analysis_chain,
    build_structured_chain,
)
from src.embeddings_rag import (
    RAGKnowledgeBase,
    build_rag_answer_chain,
    reformulate_question,
)
from src.llm_factory import (
    DEFAULT_MODELS,
    ProviderConfig,
    ProviderName,
    create_chat_model,
    create_embeddings,
    get_available_providers,
    validate_provider_credentials,
)
from src.memory import build_conversational_chain, clear_session_history, get_sqlite_history
from src.web_search import format_web_results, search_web_ddg

load_dotenv()

PROFILE_RAG = "Custom Q&A Bot (RAG)"
PROFILE_CHAINS = "Chains Playground"
PROFILE_MEMORY = "Conversational Memory"
PROFILE_EMBEDDINGS = "Embeddings Explorer"


@cl.set_chat_profiles
async def chat_profiles() -> list[cl.ChatProfile]:
    """Define the 4 exploration modes in the Chainlit profile selector."""
    return [
        cl.ChatProfile(
            name=PROFILE_RAG,
            markdown_description="Upload **PDF / TXT / MD** files and ask questions with **FAISS + BM25 Hybrid Search** and inline citations.",
            default=True,
        ),
        cl.ChatProfile(
            name=PROFILE_CHAINS,
            markdown_description="Explore **LCEL Chains**: standard chat, parallel multi-branch analysis, and Pydantic structured output.",
        ),
        cl.ChatProfile(
            name=PROFILE_MEMORY,
            markdown_description="Persistent multi-turn conversation using **SQLite + RunnableWithMessageHistory**.",
        ),
        cl.ChatProfile(
            name=PROFILE_EMBEDDINGS,
            markdown_description="Inspect **chunking and vector similarity scores** across your indexed documents.",
        ),
    ]


def _default_provider() -> ProviderName:
    env_default = os.getenv("DEFAULT_PROVIDER", "").lower()
    if env_default in ("gemini", "openai", "ollama"):
        return env_default  # type: ignore[return-value]
    return get_available_providers()[0]


async def _send_settings() -> dict[str, Any]:
    default_provider = _default_provider()
    settings = await cl.ChatSettings(
        [
            Select(
                id="provider",
                label="LLM & Embeddings Provider",
                values=["gemini", "openai", "ollama"],
                initial_value=default_provider,
            ),
            Switch(
                id="offline_mode",
                label="Offline Mode (Force Local Ollama)",
                initial_value=False,
            ),
            Select(
                id="model",
                label="Model Name (Flagship & Local)",
                values=[
                    "gemini-2.5-pro",
                    "gemini-2.5-flash",
                    "gpt-4o",
                    "gpt-4.1-mini",
                    "llama3.2",
                    "qwen2.5:7b",
                ],
                initial_value="gemini-2.5-pro" if default_provider == "gemini" else DEFAULT_MODELS[default_provider][0],
            ),
            Switch(
                id="use_web_search",
                label="Live Web Search (DuckDuckGo)",
                initial_value=True,
            ),
            Slider(
                id="temperature",
                label="Temperature",
                initial=0.2,
                min=0.0,
                max=1.0,
                step=0.1,
            ),
            Slider(
                id="top_k",
                label="RAG Top-K Chunks",
                initial=4,
                min=1,
                max=10,
                step=1,
            ),
            Switch(
                id="use_hybrid",
                label="Hybrid Search (FAISS + BM25)",
                initial=True,
            ),
            Select(
                id="chain_mode",
                label="Chains Playground Mode",
                values=["Chat", "Parallel Analysis", "Structured JSON"],
                initial_value="Chat",
            ),
        ]
    ).send()
    return settings


def _get_config() -> tuple[ProviderConfig, dict[str, Any]]:
    settings = cl.user_session.get("settings") or {}
    offline_mode = bool(settings.get("offline_mode", False))
    provider: ProviderName = "ollama" if offline_mode else settings.get("provider", _default_provider())
    raw_model = (settings.get("model") or "").strip()
    if offline_mode and (not raw_model or raw_model in DEFAULT_MODELS["gemini"] + DEFAULT_MODELS["openai"]):
        model = DEFAULT_MODELS["ollama"][0]
    else:
        model = raw_model if raw_model else DEFAULT_MODELS[provider][0]
    temperature = float(settings.get("temperature", 0.2))
    return ProviderConfig(provider=provider, model=model, temperature=temperature), settings


def _get_or_create_kb(provider: ProviderName) -> RAGKnowledgeBase:
    kb: RAGKnowledgeBase | None = cl.user_session.get("kb")
    kb_provider = cl.user_session.get("kb_provider")
    if kb is None or kb_provider != provider:
        embeddings = create_embeddings(provider)
        kb = RAGKnowledgeBase(embeddings=embeddings)
        kb.load()
        cl.user_session.set("kb", kb)
        cl.user_session.set("kb_provider", provider)
    return kb


@cl.on_chat_start
async def on_chat_start() -> None:
    """Initialize session state, settings, and welcome message."""
    settings = await _send_settings()
    cl.user_session.set("settings", settings)
    cl.user_session.set("session_id", str(uuid.uuid4()))
    cl.user_session.set("rag_history", [])

    profile = cl.user_session.get("chat_profile") or PROFILE_RAG
    provider = settings.get("provider", _default_provider())
    ok, msg = validate_provider_credentials(provider)

    status_note = (
        f"Active provider: **{provider}** (`{DEFAULT_MODELS[provider][0]}`)."
        if ok
        else f"⚠️ **{provider}** is selected, but {msg} Open **Settings** to switch to `ollama` or add the key to `.env`."
    )

    if profile == PROFILE_RAG:
        await cl.Message(
            content=(
                f"### {PROFILE_RAG}\n{status_note}\n\n"
                "Attach a `.pdf`, `.txt`, or `.md` file using the paperclip icon to index it, "
                "or ask a question if you already have an index saved. Type `/reset_kb` to clear the knowledge base."
            )
        ).send()
    elif profile == PROFILE_CHAINS:
        await cl.Message(
            content=(
                f"### {PROFILE_CHAINS}\n{status_note}\n\n"
                "Switch **Chains Playground Mode** in Settings between **Chat**, **Parallel Analysis**, and **Structured JSON**."
            )
        ).send()
    elif profile == PROFILE_MEMORY:
        await cl.Message(
            content=(
                f"### {PROFILE_MEMORY}\n{status_note}\n\n"
                "Your conversation is persisted in SQLite (`data/chat_history.db`). Type `/clear` to reset this session's memory."
            )
        ).send()
    else:
        await cl.Message(
            content=(
                f"### {PROFILE_EMBEDDINGS}\n{status_note}\n\n"
                "Attach files to index them, then send any query to inspect the top-K matching chunks and FAISS distance scores."
            )
        ).send()


@cl.on_settings_update
async def on_settings_update(settings: dict[str, Any]) -> None:
    """Update session settings when the user changes controls in the UI."""
    prev_provider = (cl.user_session.get("settings") or {}).get("provider")
    new_provider = settings.get("provider")
    if prev_provider != new_provider and new_provider in DEFAULT_MODELS:
        settings["model"] = DEFAULT_MODELS[new_provider][0]
    cl.user_session.set("settings", settings)
    await cl.Message(
        content=f"Updated settings → Provider: **{settings.get('provider')}**, Model: `{settings.get('model')}`, Temp: `{settings.get('temperature')}`"
    ).send()


async def _ingest_attachments(message: cl.Message, provider: ProviderName) -> bool:
    """Index any attached files into the RAGKnowledgeBase."""
    if not message.elements:
        return False

    supported = {".pdf", ".txt", ".md", ".markdown", ".py", ".csv", ".json"}
    file_paths: list[Path] = []
    skipped: list[str] = []

    for el in message.elements:
        if getattr(el, "path", None):
            p = Path(el.path)
            if p.suffix.lower() in supported:
                file_paths.append(p)
            else:
                skipped.append(el.name)

    if skipped:
        await cl.Message(
            content=f"Skipped unsupported files: {', '.join(skipped)}. Supported: `.pdf`, `.txt`, `.md`"
        ).send()

    if not file_paths:
        return False

    async with cl.Step(name="Indexing Documents", type="tool") as step:
        kb = _get_or_create_kb(provider)
        count = kb.ingest_files(file_paths)
        names = ", ".join(p.name for p in file_paths)
        step.output = f"Indexed {count} chunks from: {names}"

    await cl.Message(content=f"Indexed **{count}** chunks from `{names}`.").send()
    return True


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Route incoming user messages based on the active Chat Profile."""
    config, settings = _get_config()
    profile = cl.user_session.get("chat_profile") or PROFILE_RAG
    text = message.content.strip()

    ok, err_msg = validate_provider_credentials(config.provider)
    if not ok:
        await cl.Message(
            content=f"⚠️ {err_msg}\n\nPlease add it to `.env` and restart, or switch to **ollama** in Settings."
        ).send()
        return

    # Handle slash-like utility commands
    if text == "/clear":
        session_id = cl.user_session.get("session_id")
        clear_session_history(session_id)
        cl.user_session.set("rag_history", [])
        await cl.Message(content="Cleared conversation memory for this session.").send()
        return

    if text == "/reset_kb":
        kb = _get_or_create_kb(config.provider)
        kb.clear()
        await cl.Message(content="Cleared the vector store and knowledge base.").send()
        return

    # Handle file uploads if attached
    if message.elements:
        try:
            ingested = await _ingest_attachments(message, config.provider)
            if ingested and not text:
                return
        except Exception as exc:
            await cl.Message(content=f"Error indexing files: `{exc}`").send()
            return

    if not text:
        return

    try:
        llm = create_chat_model(config)
    except Exception as exc:
        await cl.Message(content=f"Failed to initialize `{config.provider}` model: `{exc}`").send()
        return

    try:
        if profile == PROFILE_RAG:
            await _handle_rag(text, llm, config.provider, settings)
        elif profile == PROFILE_CHAINS:
            await _handle_chains(text, llm, settings)
        elif profile == PROFILE_MEMORY:
            await _handle_memory(text, llm)
        elif profile == PROFILE_EMBEDDINGS:
            await _handle_embeddings_explorer(text, config.provider, settings)
    except Exception as exc:
        await cl.Message(
            content=(
                f"⚠️ Error while generating response with **{config.provider}** (`{config.model}`):\n"
                f"`{exc}`\n\n"
                "Check that your API key in `.env` is valid (or enable **Offline Mode** in Settings if using local Ollama)."
            )
        ).send()


async def _handle_rag(
    query: str,
    llm: Any,
    provider: ProviderName,
    settings: dict[str, Any],
) -> None:
    kb = _get_or_create_kb(provider)
    rag_history: list[Any] = cl.user_session.get("rag_history", [])
    top_k = int(settings.get("top_k", 4))
    use_hybrid = bool(settings.get("use_hybrid", True))
    offline_mode = bool(settings.get("offline_mode", False))
    use_web_search = bool(settings.get("use_web_search", True)) and not offline_mode

    context_sections: list[str] = []
    all_citations: list[str] = []
    elements: list[cl.Text] = []

    standalone_query = query
    if kb.vectorstore is not None or use_web_search:
        standalone_query = await asyncio.to_thread(reformulate_question, llm, query, rag_history)

    # 1. Document retrieval (if documents are indexed)
    if kb.vectorstore is not None:
        async with cl.Step(name="Document Retrieval", type="retriever") as step:
            retrieval = await asyncio.to_thread(
                kb.retrieve, standalone_query, top_k=top_k, use_hybrid=use_hybrid
            )
            mode_label = "Hybrid (Vector + BM25)" if use_hybrid else "Vector Search"
            step.output = (
                f"Mode: {mode_label}\n"
                f"Search query: {standalone_query}\n"
                f"Retrieved {len(retrieval.documents)} chunks:\n" + "\n".join(retrieval.citations)
            )
            if retrieval.context_text:
                context_sections.append(retrieval.context_text)
                all_citations.extend(retrieval.citations)
                elements.extend(
                    cl.Text(name=citation, content=doc.page_content, display="inline")
                    for citation, doc in zip(retrieval.citations, retrieval.documents)
                )

    # 2. Live DuckDuckGo Web Search (when enabled and online)
    if use_web_search:
        async with cl.Step(name="Live Web Search (DuckDuckGo)", type="tool") as step:
            web_results, web_err = await asyncio.to_thread(search_web_ddg, standalone_query, 5)
            if web_err:
                step.output = f"{web_err} — falling back to model knowledge."
            else:
                web_context, web_citations = format_web_results(web_results)
                step.output = (
                    f"Query: {standalone_query}\n"
                    f"Found {len(web_results)} web results."
                )
                if web_context:
                    context_sections.append(web_context)
                    all_citations.extend(web_citations)

    # 3. Stream answer (using combined doc + web context, or general knowledge)
    combined_context = "\n\n===\n\n".join(context_sections) if context_sections else "No external context provided."
    chain = build_rag_answer_chain(llm, allow_general_fallback=True)
    response_msg = cl.Message(content="")
    full_answer = ""

    async for chunk in chain.astream(
        {
            "context": combined_context,
            "history": rag_history[-8:],
            "question": query,
        }
    ):
        full_answer += chunk
        await response_msg.stream_token(chunk)

    response_msg.elements = elements
    if all_citations:
        await response_msg.stream_token(
            "\n\n**Sources:** " + " · ".join(all_citations)
        )
    await response_msg.send()

    rag_history.extend([HumanMessage(content=query), AIMessage(content=full_answer)])
    cl.user_session.set("rag_history", rag_history)


async def _handle_chains(text: str, llm: Any, settings: dict[str, Any]) -> None:
    mode = settings.get("chain_mode", "Chat")

    if mode == "Chat":
        chain = build_chat_chain(llm)
        msg = cl.Message(content="")
        async for chunk in chain.astream({"input": text}):
            await msg.stream_token(chunk)
        await msg.send()
        return

    if mode == "Parallel Analysis":
        async with cl.Step(name="Running RunnableParallel (3 branches)", type="run") as step:
            chain = build_parallel_analysis_chain(llm)
            result = await chain.ainvoke({"text": text})
            step.output = "Completed summary, takeaways, and follow-up questions."
        formatted = (
            f"### Summary\n{result['summary']}\n\n"
            f"### Key Takeaways\n{result['takeaways']}\n\n"
            f"### Follow-up Questions\n{result['follow_up_questions']}"
        )
        await cl.Message(content=formatted).send()
        return

    if mode == "Structured JSON":
        async with cl.Step(name="Running Structured Output Chain", type="run") as step:
            chain = build_structured_chain(llm)
            result = await chain.ainvoke({"text": text})
            step.output = "Validated against TopicAnalysis Pydantic schema."
        await cl.Message(
            content=f"```json\n{json.dumps(result.model_dump(), indent=2)}\n```"
        ).send()


async def _handle_memory(text: str, llm: Any) -> None:
    session_id = cl.user_session.get("session_id")
    chain = build_conversational_chain(llm)

    msg = cl.Message(content="")
    async for chunk in chain.astream(
        {"input": text},
        config={"configurable": {"session_id": session_id}},
    ):
        await msg.stream_token(chunk)
    await msg.send()

    history = get_sqlite_history(session_id)
    turn_count = len(history.messages) // 2
    await cl.Message(content=f"_Session `{session_id[:8]}` · {turn_count} turns saved in SQLite._").send()


async def _handle_embeddings_explorer(
    query: str,
    provider: ProviderName,
    settings: dict[str, Any],
) -> None:
    kb = _get_or_create_kb(provider)
    if kb.vectorstore is None:
        await cl.Message(
            content="No documents indexed yet. Attach a `.pdf`, `.txt`, or `.md` file to explore embeddings!"
        ).send()
        return

    top_k = int(settings.get("top_k", 4))
    results = kb.similarity_search_with_scores(query, top_k=top_k)

    lines = [f"### Top {len(results)} Semantic Matches for: `{query}`\n"]
    for idx, (doc, score) in enumerate(results, start=1):
        filename = doc.metadata.get("filename", "doc")
        chunk_idx = doc.metadata.get("chunk_index", "?")
        preview = doc.page_content[:300].replace("\n", " ")
        lines.append(
            f"**{idx}. `{filename}` (chunk {chunk_idx}) — L2 Distance: `{score:.4f}`**\n> {preview}...\n"
        )
    await cl.Message(content="\n".join(lines)).send()
