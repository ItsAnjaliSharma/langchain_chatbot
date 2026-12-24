"""Document ingestion, chunking, FAISS + BM25 hybrid retrieval, and history-aware RAG."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_VECTORSTORE_DIR = os.getenv("VECTORSTORE_DIR", "data/vectorstore")


@dataclass
class RetrievalResult:
    """Retrieved documents and formatted context/citations."""

    documents: list[Document]
    context_text: str
    citations: list[str]


def load_documents(file_paths: list[str | Path]) -> list[Document]:
    """Load PDF, TXT, or Markdown files into LangChain Document objects."""
    docs: list[Document] = []
    for raw_path in file_paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".pdf":
            loader = PyPDFLoader(str(path))
            loaded = loader.load()
        elif suffix in {".txt", ".md", ".markdown", ".py", ".csv", ".json"}:
            loader = TextLoader(str(path), encoding="utf-8")
            loaded = loader.load()
        else:
            raise ValueError(f"Unsupported file type: {suffix}. Supported: .pdf, .txt, .md")

        for doc in loaded:
            doc.metadata["filename"] = path.name
        docs.extend(loaded)
    return docs


def split_documents(
    docs: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Split documents into overlapping chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
    return chunks


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    k: int = 60,
    top_n: int = 4,
) -> list[Document]:
    """Combine multiple ranked document lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for doc_list in ranked_lists:
        for rank, doc in enumerate(doc_list):
            key = f"{doc.metadata.get('filename', '')}:{doc.metadata.get('chunk_index', '')}:{doc.page_content[:80]}"
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)

    sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    return [doc_map[key] for key in sorted_keys[:top_n]]


class RAGKnowledgeBase:
    """Manages InMemoryVectorStore (persisted to JSON) + optional BM25 hybrid retrieval."""

    def __init__(
        self,
        embeddings: Embeddings,
        persist_dir: str = DEFAULT_VECTORSTORE_DIR,
    ) -> None:
        self.embeddings = embeddings
        self.persist_dir = Path(persist_dir)
        self.vectorstore: InMemoryVectorStore | None = None
        self.chunks: list[Document] = []
        self.bm25: BM25Retriever | None = None

    def ingest_files(
        self,
        file_paths: list[str | Path],
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ) -> int:
        """Load, chunk, and index files into the vector store and BM25."""
        docs = load_documents(file_paths)
        new_chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not new_chunks:
            return 0

        self.chunks.extend(new_chunks)
        if self.vectorstore is None:
            self.vectorstore = InMemoryVectorStore.from_documents(new_chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(new_chunks)

        self.bm25 = BM25Retriever.from_documents(self.chunks)
        self.save()
        return len(new_chunks)

    def save(self) -> None:
        """Persist the vector store to disk."""
        if self.vectorstore is not None:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self.vectorstore.dump(str(self.persist_dir / "vectorstore.json"))

    def load(self) -> bool:
        """Load an existing vector store from disk if present."""
        index_file = self.persist_dir / "vectorstore.json"
        if not index_file.exists():
            return False
        self.vectorstore = InMemoryVectorStore.load(
            str(index_file),
            self.embeddings,
        )
        self.chunks = [
            Document(page_content=item["text"], metadata=item.get("metadata", {}))
            for item in self.vectorstore.store.values()
        ]
        if self.chunks:
            self.bm25 = BM25Retriever.from_documents(self.chunks)
        return True

    def clear(self) -> None:
        """Reset the in-memory and on-disk knowledge base."""
        self.vectorstore = None
        self.chunks = []
        self.bm25 = None
        if self.persist_dir.exists():
            for item in self.persist_dir.iterdir():
                item.unlink()

    def similarity_search_with_scores(
        self, query: str, top_k: int = 4
    ) -> list[tuple[Document, float]]:
        """Run semantic similarity search and return (Document, distance_score) pairs."""
        if self.vectorstore is None:
            return []
        return self.vectorstore.similarity_search_with_score(query, k=top_k)

    def retrieve(self, query: str, top_k: int = 4, use_hybrid: bool = True) -> RetrievalResult:
        """Retrieve relevant chunks using either Hybrid (FAISS + BM25) or Vector-only search."""
        if self.vectorstore is None:
            return RetrievalResult(documents=[], context_text="", citations=[])

        vector_docs = self.vectorstore.similarity_search(query, k=top_k)

        if use_hybrid and self.bm25 is not None:
            self.bm25.k = top_k
            bm25_docs = self.bm25.invoke(query)
            docs = reciprocal_rank_fusion([vector_docs, bm25_docs], top_n=top_k)
        else:
            docs = vector_docs

        context_parts: list[str] = []
        citations: list[str] = []
        for i, doc in enumerate(docs, start=1):
            filename = doc.metadata.get("filename", "document")
            page = doc.metadata.get("page")
            page_label = f", p. {page + 1}" if isinstance(page, int) else ""
            citation = f"[{i}] {filename}{page_label}"
            citations.append(citation)
            context_parts.append(f"Source {citation}:\n{doc.page_content}")

        return RetrievalResult(
            documents=docs,
            context_text="\n\n---\n\n".join(context_parts),
            citations=citations,
        )


def reformulate_question(
    llm: BaseChatModel,
    question: str,
    chat_history: list[BaseMessage],
) -> str:
    """Rewrite a follow-up question into a standalone search query using chat history."""
    if not chat_history:
        return question

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Given the chat history and the latest user question, rewrite the question "
                "so it is completely standalone and self-contained for document search. "
                "Do NOT answer the question—only return the rewritten query.",
            ),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"history": chat_history[-6:], "question": question}).strip()


def build_rag_answer_chain(
    llm: BaseChatModel,
    allow_general_fallback: bool = True,
) -> Any:
    """Build the Q&A prompt chain that cites sources when relevant."""
    if allow_general_fallback:
        system_msg = (
            "You are a helpful AI assistant. When the provided document context is relevant "
            "to the user's question, answer using the context and cite sources inline like [1], [2]. "
            "If the user is having a general conversation or the context does not cover the topic, "
            "answer helpfully using your general knowledge.\n\n"
            "Context:\n{context}"
        )
    else:
        system_msg = (
            "You are a precise Q&A assistant. Answer the user's question using ONLY the "
            "provided context below. Cite sources inline using their bracketed number like [1], [2]. "
            "If the context does not contain the answer, say clearly: "
            "'I could not find that information in the uploaded documents.'\n\n"
            "Context:\n{context}"
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_msg),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ]
    )
    return prompt | llm | StrOutputParser()
