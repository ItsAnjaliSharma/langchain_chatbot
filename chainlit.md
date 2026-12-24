# LangChain Exploration & Custom Q&A Bot

Welcome! Use the **Chat Profile** selector at the top to switch between modes:

1. **Custom Q&A Bot (RAG)** — Attach `.pdf`, `.txt`, or `.md` files to index them with FAISS + BM25 hybrid search and ask grounded questions with source citations.
2. **Chains Playground** — Test LCEL prompt chains, parallel analysis pipelines, and Pydantic structured outputs.
3. **Conversational Memory** — Multi-turn chat backed by SQLite `RunnableWithMessageHistory` (type `/clear` to reset).
4. **Embeddings Explorer** — Query your indexed documents and inspect raw semantic similarity distance scores.

Open **Settings** (gear icon) anytime to switch between **Gemini**, **OpenAI**, and **Ollama**, adjust temperature, or toggle Hybrid Search.
