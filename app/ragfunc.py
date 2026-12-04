"""Ingestion, chunking and retrieval helpers for the RAG application."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ChunkingStrategy = Literal["fixed", "recursive", "semantic"]


class BatchedOllamaEmbeddings(OllamaEmbeddings):
    """OllamaEmbeddings that sends documents in batches.

    One request with every text can overwhelm a local Ollama embedding runner (seen on Windows
    with ~1,400 sentences during semantic chunking). Results are identical to a single call.
    """

    batch_size: int = 64

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [
            vector
            for start in range(0, len(texts), self.batch_size)
            for vector in super().embed_documents(texts[start : start + self.batch_size])
        ]


def load_document(path: str | Path) -> list[Document]:
    """Load a UTF-8 text file or every text-bearing page of a PDF."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Document not found: {source}")

    if source.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        pages = PdfReader(str(source)).pages
        documents = [
            Document(page_content=page.extract_text() or "", metadata={"source": str(source), "page": number})
            for number, page in enumerate(pages, start=1)
        ]
        documents = [document for document in documents if document.page_content.strip()]
        if not documents:
            raise ValueError(f"No extractable text found in PDF: {source}")
        return documents

    text = source.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Document is empty: {source}")
    return [Document(page_content=text, metadata={"source": str(source), "page": 1})]


def fixed_size_chunks(documents: list[Document], chunk_size: int = 800, chunk_overlap: int = 100) -> list[Document]:
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and chunk_overlap must be in [0, chunk_size)")
    step = chunk_size - chunk_overlap
    result: list[Document] = []
    for document in documents:
        for offset in range(0, len(document.page_content), step):
            text = document.page_content[offset : offset + chunk_size]
            if text.strip():
                result.append(
                    Document(
                        page_content=text,
                        metadata={**document.metadata, "offset": offset, "start_index": offset},
                    )
                )
    return result


def recursive_chunks(documents: list[Document], chunk_size: int = 800, chunk_overlap: int = 100) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def semantic_chunks(documents: list[Document], embeddings: OllamaEmbeddings, similarity_threshold: float = 0.72) -> list[Document]:
    """Join adjacent sentences whose embeddings are sufficiently similar."""
    if not 0 <= similarity_threshold <= 1:
        raise ValueError("similarity_threshold must be between 0 and 1")
    result: list[Document] = []
    for document in documents:
        sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", document.page_content) if sentence.strip()]
        if not sentences:
            continue
        vectors = embeddings.embed_documents(sentences)
        # Character offset of each sentence in the source, so chunks can cite their line.
        starts: list[int] = []
        cursor = 0
        for sentence in sentences:
            position = document.page_content.find(sentence, cursor)
            starts.append(position)
            if position >= 0:
                cursor = position + len(sentence)
        current = [sentences[0]]
        current_start = starts[0]
        for sentence, sentence_start, prior, current_vector in zip(sentences[1:], starts[1:], vectors, vectors[1:]):
            dot = sum(left * right for left, right in zip(prior, current_vector))
            prior_norm = sum(value * value for value in prior) ** 0.5
            current_norm = sum(value * value for value in current_vector) ** 0.5
            similarity = dot / (prior_norm * current_norm) if prior_norm and current_norm else 0.0
            if similarity >= similarity_threshold:
                current.append(sentence)
            else:
                result.append(
                    Document(
                        page_content=" ".join(current),
                        metadata={**document.metadata, "start_index": current_start},
                    )
                )
                current = [sentence]
                current_start = sentence_start
        result.append(
            Document(
                page_content=" ".join(current),
                metadata={**document.metadata, "start_index": current_start},
            )
        )
    return result


def chunk_documents(
    documents: list[Document], strategy: str = "recursive", chunk_size: int = 800, chunk_overlap: int = 100,
    embeddings: OllamaEmbeddings | None = None,
) -> list[Document]:
    if strategy == "fixed":
        return fixed_size_chunks(documents, chunk_size, chunk_overlap)
    if strategy == "recursive":
        return recursive_chunks(documents, chunk_size, chunk_overlap)
    if strategy == "semantic":
        if embeddings is None:
            raise ValueError("semantic chunking requires embeddings")
        return semantic_chunks(documents, embeddings)
    raise ValueError(f"Unknown chunking strategy: {strategy}")
