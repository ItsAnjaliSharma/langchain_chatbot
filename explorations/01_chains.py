"""Exploration 01: LLMs, Prompt Templates, and LCEL Chains."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chains import build_chat_chain, build_parallel_analysis_chain
from src.llm_factory import ProviderConfig, ProviderName, create_chat_model


def main() -> None:
    provider: ProviderName = os.getenv("DEFAULT_PROVIDER", "gemini")  # type: ignore[assignment]
    llm = create_chat_model(ProviderConfig(provider=provider, temperature=0.2))

    print("=== 1. Basic LCEL Chat Chain ===")
    chat_chain = build_chat_chain(llm, system_prompt="Explain concepts clearly in 2 sentences.")
    print(chat_chain.invoke({"input": "What is LangChain Expression Language (LCEL)?"}))

    print("\n=== 2. Parallel LCEL Analysis Chain ===")
    parallel_chain = build_parallel_analysis_chain(llm)
    result = parallel_chain.invoke(
        {"text": "Retrieval-Augmented Generation (RAG) combines vector search with LLMs to reduce hallucinations."}
    )
    for key, value in result.items():
        print(f"\n[{key.upper()}]\n{value}")


if __name__ == "__main__":
    main()
