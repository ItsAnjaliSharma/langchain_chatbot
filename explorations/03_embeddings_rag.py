"""Exploration 03: Embeddings, FAISS + BM25 Hybrid Search, and Custom RAG Q&A."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings_rag import RAGKnowledgeBase, build_rag_answer_chain
from src.llm_factory import ProviderConfig, ProviderName, create_chat_model, create_embeddings


def main() -> None:
    provider: ProviderName = os.getenv("DEFAULT_PROVIDER", "gemini")  # type: ignore[assignment]
    llm = create_chat_model(ProviderConfig(provider=provider, temperature=0.1))
    embeddings = create_embeddings(provider)

    with tempfile.TemporaryDirectory() as tmpdir:
        sample_file = Path(tmpdir) / "langchain_notes.md"
        sample_file.write_text(
            "# LangChain Overview\n"
            "LCEL (LangChain Expression Language) uses the pipe operator `|` to compose runnables.\n"
            "FAISS is a library for efficient similarity search and clustering of dense vectors.\n"
            "BM25 is a lexical ranking function used for keyword-based retrieval.\n",
            encoding="utf-8",
        )

        kb = RAGKnowledgeBase(embeddings=embeddings, persist_dir=str(Path(tmpdir) / "vs"))
        chunks_count = kb.ingest_files([sample_file])
        print(f"Indexed {chunks_count} chunks.")

        query = "What is LCEL?"
        retrieval = kb.retrieve(query, top_k=2, use_hybrid=True)
        print("Citations:", retrieval.citations)

        rag_chain = build_rag_answer_chain(llm)
        answer = rag_chain.invoke(
            {"context": retrieval.context_text, "history": [], "question": query}
        )
        print("\nAnswer:\n", answer)


if __name__ == "__main__":
    main()
