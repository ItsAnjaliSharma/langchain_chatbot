"""Unit tests for chains, SQLite memory, and hybrid RAG retrieval."""

from __future__ import annotations

from pathlib import Path

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.chains import build_chat_chain, build_parallel_analysis_chain
from src.embeddings_rag import RAGKnowledgeBase, build_rag_answer_chain, reciprocal_rank_fusion
from src.memory import build_conversational_chain, clear_session_history, get_sqlite_history


def test_chat_and_parallel_chains() -> None:
    llm = FakeListChatModel(responses=["LCEL uses the pipe operator."])
    chain = build_chat_chain(llm)
    out = chain.invoke({"input": "What is LCEL?"})
    assert "LCEL" in out

    parallel_llm = FakeListChatModel(
        responses=["Short summary.", "- Point 1", "1. Why?"]
    )
    parallel_chain = build_parallel_analysis_chain(parallel_llm)
    result = parallel_chain.invoke({"text": "Some sample text"})
    assert set(result.keys()) == {"summary", "takeaways", "follow_up_questions"}


def test_sqlite_memory_persistence(tmp_path: Path) -> None:
    db_file = str(tmp_path / "test_history.db")
    session_id = "test-session"
    clear_session_history(session_id, db_path=db_file)

    llm = FakeListChatModel(responses=["Hello!", "Your name is Alice."])
    chain = build_conversational_chain(llm, db_path=db_file, max_turns=5)
    cfg = {"configurable": {"session_id": session_id}}

    r1 = chain.invoke({"input": "Hi, I am Alice."}, config=cfg)
    r2 = chain.invoke({"input": "What is my name?"}, config=cfg)

    assert r1 == "Hello!"
    assert r2 == "Your name is Alice."

    history = get_sqlite_history(session_id, db_path=db_file)
    assert len(history.messages) == 4


def test_rag_ingest_hybrid_retrieve_and_persist(tmp_path: Path) -> None:
    doc_path = tmp_path / "guide.md"
    doc_path.write_text(
        "LangChain supports LCEL pipelines.\n\n"
        "FAISS stores dense vector embeddings for fast similarity search.\n\n"
        "BM25 provides exact keyword matching.",
        encoding="utf-8",
    )

    embeddings = DeterministicFakeEmbedding(size=32)
    vs_dir = str(tmp_path / "vectorstore")

    kb = RAGKnowledgeBase(embeddings=embeddings, persist_dir=vs_dir)
    count = kb.ingest_files([doc_path], chunk_size=120, chunk_overlap=20)
    assert count >= 1

    # Reload from disk
    kb_reloaded = RAGKnowledgeBase(embeddings=embeddings, persist_dir=vs_dir)
    assert kb_reloaded.load() is True

    retrieval = kb_reloaded.retrieve("FAISS vector embeddings", top_k=2, use_hybrid=True)
    assert len(retrieval.documents) >= 1
    assert any("guide.md" in c for c in retrieval.citations)

    # Verify RRF deduplicates and returns top_n
    fused = reciprocal_rank_fusion([retrieval.documents, retrieval.documents], top_n=2)
    assert len(fused) <= 2

    # Verify RAG answer chain
    llm = FakeListChatModel(responses=["FAISS stores dense vector embeddings [1]."])
    rag_chain = build_rag_answer_chain(llm)
    answer = rag_chain.invoke(
        {"context": retrieval.context_text, "history": [], "question": "What does FAISS do?"}
    )
    assert "[1]" in answer


def test_web_search_formatting() -> None:
    from src.web_search import WebSearchResult, format_web_results

    results = [
        WebSearchResult(
            title="LangChain Docs",
            href="https://python.langchain.com",
            body="LangChain is a framework for developing applications powered by LLMs.",
        )
    ]
    ctx, citations = format_web_results(results)
    assert "[W1]" in ctx
    assert "LangChain Docs" in citations[0]
    assert "https://python.langchain.com" in citations[0]
