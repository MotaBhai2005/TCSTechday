"""End-to-end Gemini RAG pipeline: ingestion, embedding, retrieval, and generation."""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict
from typing import Iterator, Sequence

from google.genai import types

from .config import DEFAULT_SYSTEM_PROMPT, KeyPool, Settings
from .document_loader import Chunk, chunk_text, extract_text_from_bytes
from .vector_store import SearchResult, VectorStore

EMBED_BATCH_SIZE = 50


class RAGPipeline:
    """Coordinates document ingestion, Gemini embeddings, retrieval, and generation."""

    def __init__(
        self,
        settings: Settings,
        key_pool: KeyPool,
        vector_store: VectorStore,
    ) -> None:
        self.settings = settings
        self.key_pool = key_pool
        self.vector_store = vector_store

    def _embed_texts(
        self,
        texts: Sequence[str],
        task_type: str,
        embedding_model: str,
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = list(texts[i : i + EMBED_BATCH_SIZE])

            def _call(client):
                resp = client.models.embed_content(
                    model=embedding_model,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                return [list(emb.values) for emb in resp.embeddings]

            vectors.extend(self.key_pool.execute_with_rotation(_call))
        return vectors

    def ingest_text(
        self,
        text: str,
        filename: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        embedding_model: str | None = None,
    ) -> dict:
        """Chunk, embed, and store raw text in the vector store."""
        doc_id = uuid.uuid4().hex[:12]
        c_size = chunk_size or self.settings.chunk_size
        c_overlap = chunk_overlap if chunk_overlap is not None else self.settings.chunk_overlap
        e_model = embedding_model or self.settings.embedding_model

        chunks: list[Chunk] = chunk_text(
            text=text,
            doc_id=doc_id,
            filename=filename,
            chunk_size=c_size,
            chunk_overlap=c_overlap,
        )
        if not chunks:
            raise ValueError(f"No extractable text found in '{filename}'.")

        embeddings = self._embed_texts(
            [c.text for c in chunks],
            task_type="RETRIEVAL_DOCUMENT",
            embedding_model=e_model,
        )
        return self.vector_store.add_document(
            doc_id=doc_id,
            filename=filename,
            chunks=chunks,
            embeddings=embeddings,
            embedding_model=e_model,
        )

    def ingest_file(
        self,
        filename: str,
        raw_bytes: bytes,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        embedding_model: str | None = None,
    ) -> dict:
        """Extract text from uploaded file bytes and ingest into the vector store."""
        text = extract_text_from_bytes(filename=filename, raw_bytes=raw_bytes)
        return self.ingest_text(
            text=text,
            filename=filename,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=embedding_model,
        )

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        embedding_model: str | None = None,
    ) -> list[SearchResult]:
        """Embed the query and retrieve top-k matching chunks from the vector store."""
        stats = self.vector_store.stats()
        if stats["chunk_count"] == 0:
            return []

        e_model = embedding_model or stats["embedding_model"] or self.settings.embedding_model
        q_vecs = self._embed_texts(
            [question],
            task_type="RETRIEVAL_QUERY",
            embedding_model=e_model,
        )
        k = top_k or self.settings.top_k
        return self.vector_store.search(q_vecs[0], top_k=k)

    @staticmethod
    def build_prompt(
        question: str,
        sources: Sequence[SearchResult],
        history: Sequence[dict] | None = None,
    ) -> str:
        """Assemble retrieved context, recent conversation history, and user question."""
        parts: list[str] = []

        if sources:
            ctx_blocks: list[str] = []
            for idx, src in enumerate(sources, start=1):
                ctx_blocks.append(
                    f"[{idx}] Source: {src.filename} (chunk {src.chunk_index}, score {src.score:.3f})\n"
                    f"{src.text}"
                )
            parts.append("### Retrieved Context\n" + "\n\n---\n\n".join(ctx_blocks))
        else:
            parts.append(
                "### Retrieved Context\n(No documents are currently indexed in the knowledge base.)"
            )

        if history:
            recent = list(history)[-6:]
            turns = []
            for msg in recent:
                role = "User" if msg.get("role") == "user" else "Assistant"
                content = str(msg.get("content", "")).strip()
                if content:
                    turns.append(f"{role}: {content}")
            if turns:
                parts.append("### Recent Conversation\n" + "\n".join(turns))

        parts.append(f"### User Question\n{question}")
        return "\n\n".join(parts)

    def query(
        self,
        question: str,
        top_k: int | None = None,
        model: str | None = None,
        embedding_model: str | None = None,
        temperature: float | None = None,
        system_prompt: str | None = None,
        history: Sequence[dict] | None = None,
    ) -> dict:
        """Run full RAG retrieval and return a grounded Gemini response."""
        started = time.perf_counter()
        gen_model = model or self.settings.generation_model
        temp = self.settings.temperature if temperature is None else temperature
        sys_instruction = (system_prompt or DEFAULT_SYSTEM_PROMPT).strip()

        sources = self.retrieve(
            question=question,
            top_k=top_k,
            embedding_model=embedding_model,
        )
        prompt = self.build_prompt(question=question, sources=sources, history=history)

        def _call(client):
            resp = client.models.generate_content(
                model=gen_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=sys_instruction,
                    temperature=temp,
                ),
            )
            return resp.text or ""

        answer = self.key_pool.execute_with_rotation(_call)
        latency_ms = int((time.perf_counter() - started) * 1000)

        return {
            "answer": answer,
            "sources": [asdict(s) for s in sources],
            "model": gen_model,
            "latency_ms": latency_ms,
        }

    def stream_query(
        self,
        question: str,
        top_k: int | None = None,
        model: str | None = None,
        embedding_model: str | None = None,
        temperature: float | None = None,
        system_prompt: str | None = None,
        history: Sequence[dict] | None = None,
    ) -> Iterator[dict]:
        """Retrieve context and stream Gemini response deltas as structured events."""
        started = time.perf_counter()
        gen_model = model or self.settings.generation_model
        temp = self.settings.temperature if temperature is None else temperature
        sys_instruction = (system_prompt or DEFAULT_SYSTEM_PROMPT).strip()

        sources = self.retrieve(
            question=question,
            top_k=top_k,
            embedding_model=embedding_model,
        )
        yield {"type": "sources", "sources": [asdict(s) for s in sources]}

        prompt = self.build_prompt(question=question, sources=sources, history=history)

        def _open_and_prime_stream(client):
            stream_iter = iter(
                client.models.generate_content_stream(
                    model=gen_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=sys_instruction,
                        temperature=temp,
                    ),
                )
            )
            first_chunk = next(stream_iter, None)
            return first_chunk, stream_iter

        first_chunk, stream_iter = self.key_pool.execute_with_rotation(_open_and_prime_stream)
        if first_chunk is not None:
            first_text = getattr(first_chunk, "text", None)
            if first_text:
                yield {"type": "chunk", "text": first_text}

        for chunk in stream_iter:
            text = getattr(chunk, "text", None)
            if text:
                yield {"type": "chunk", "text": text}

        latency_ms = int((time.perf_counter() - started) * 1000)
        yield {"type": "done", "model": gen_model, "latency_ms": latency_ms}
