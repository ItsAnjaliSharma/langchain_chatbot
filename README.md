# LangChain Python Exploration & Custom Q&A Bot

A comprehensive exploration of LLMs and the **LangChain** framework (LCEL chains, persistent SQLite memory, embeddings, and hybrid RAG) with a **Chainlit** web UI and **multi-provider** support (**Google Gemini**, **OpenAI**, and **Ollama**).

## Features

- **Multi-Provider Support (`src/llm_factory.py`):** Switch live in the UI between **Google Gemini**, **OpenAI**, and **local Ollama** models & embeddings.
- **Custom Q&A Bot with Hybrid RAG (`src/embeddings_rag.py`):**
  - Upload `.pdf`, `.txt`, or `.md` files directly in Chainlit.
  - Combines **FAISS** semantic search + **BM25** keyword search via **Reciprocal Rank Fusion (RRF)**.
  - History-aware query reformulation for natural follow-up questions.
  - Token-by-token streaming with expandable retrieval steps and inline source citations.
- **LCEL Chains Playground (`src/chains.py`):** Standard chat chains, `RunnableParallel` multi-branch analysis, and Pydantic structured JSON output.
- **Persistent Memory (`src/memory.py`):** `RunnableWithMessageHistory` backed by SQLite (`data/chat_history.db`) with turn-window trimming.
- **Embeddings Explorer:** Inspect top-K semantic matches and FAISS L2 distance scores.

## Setup

1. **Copy `.env.example` to `.env`** and add at least one API key (or run Ollama locally):
   ```powershell
   Copy-Item .env.example .env
   ```
2. **Install dependencies** (already managed with `uv`):
   ```powershell
   uv sync
   ```

## Run the Chainlit UI

```powershell
uv run chainlit run app.py -w
```

Then open `http://localhost:8000` in your browser. Use the **Chat Profile** dropdown at the top to switch between:
- **Custom Q&A Bot (RAG)**
- **Chains Playground**
- **Conversational Memory**
- **Embeddings Explorer**

## Run Standalone Explorations & Tests

```powershell
# Run unit tests (no API key required)
uv run pytest

# Run standalone exploration scripts
uv run python explorations/01_chains.py
uv run python explorations/02_memory.py
uv run python explorations/03_embeddings_rag.py
```
