"""Unit and API tests for the Gemini RAG boilerplate."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app import create_app
from rag.config import KeyPool, Settings
from rag.document_loader import chunk_text, extract_text_from_bytes
from rag.pipeline import RAGPipeline
from rag.vector_store import VectorStore


def _deterministic_vec(text: str) -> list[float]:
    """Produce a tiny deterministic 4D embedding based on keyword presence."""
    lower = text.lower()
    return [
        1.0 if "judg" in lower or "score" in lower else 0.1,
        1.0 if "deadline" in lower or "submit" in lower else 0.1,
        1.0 if "gemini" in lower or "model" in lower else 0.1,
        0.2,
    ]


class _FakeModels:
    def __init__(self, key: str, fail_429_keys: set[str] | None = None) -> None:
        self.key = key
        self.fail_429_keys = fail_429_keys or set()

    def embed_content(self, *, model: str, contents, config=None):
        if self.key in self.fail_429_keys:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded")
        items = [contents] if isinstance(contents, str) else list(contents)
        embeddings = [SimpleNamespace(values=_deterministic_vec(text)) for text in items]
        return SimpleNamespace(embeddings=embeddings)

    def generate_content(self, *, model: str, contents: str, config=None):
        if self.key in self.fail_429_keys:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded")
        return SimpleNamespace(text=f"Grounded answer from {model} via key {self.key}.")

    def generate_content_stream(self, *, model: str, contents: str, config=None):
        if self.key in self.fail_429_keys:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded")
        yield SimpleNamespace(text="Grounded ")
        yield SimpleNamespace(text="stream answer.")


class _FakeClient:
    def __init__(self, key: str, fail_429_keys: set[str] | None = None) -> None:
        self.models = _FakeModels(key=key, fail_429_keys=fail_429_keys)


def test_chunk_text_overlap_and_boundaries():
    text = ("Paragraph one has details about judging criteria.\n\n" * 8).strip()
    chunks = chunk_text(text, doc_id="d1", filename="brief.md", chunk_size=140, chunk_overlap=30)
    assert len(chunks) >= 2
    assert all(c.doc_id == "d1" and c.filename == "brief.md" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_extract_text_rejects_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text_from_bytes("archive.zip", b"1234")


def test_vector_store_persistence_search_and_delete(tmp_path: Path):
    store = VectorStore(tmp_path)
    c1 = chunk_text("Judging criteria weights 35 percent.", doc_id="doc1", filename="a.txt")
    c2 = chunk_text("Submit your video before 17:00 IST.", doc_id="doc2", filename="b.txt")

    store.add_document("doc1", "a.txt", c1, [_deterministic_vec(c1[0].text)], "gemini-embedding-001")
    store.add_document("doc2", "b.txt", c2, [_deterministic_vec(c2[0].text)], "gemini-embedding-001")

    # Reload from disk to verify persistence
    reloaded = VectorStore(tmp_path)
    assert reloaded.stats()["document_count"] == 2
    assert reloaded.stats()["chunk_count"] == 2

    hits = reloaded.search(_deterministic_vec("How is judging scored?"), top_k=1)
    assert len(hits) == 1
    assert hits[0].doc_id == "doc1"

    assert reloaded.delete_document("doc1") is True
    assert reloaded.delete_document("missing") is False
    assert reloaded.stats()["document_count"] == 1


def test_key_pool_rotation_and_failover():
    used_keys: list[str] = []
    pool = KeyPool(
        keys=["bad_key_1234", "good_key_5678"],
        client_factory=lambda k: _FakeClient(k, fail_429_keys={"bad_key_1234"}),
    )

    def _op(client: _FakeClient) -> str:
        used_keys.append(client.models.key)
        return client.models.generate_content(model="gemini-3.8-flash", contents="hi").text

    result = pool.execute_with_rotation(_op)
    assert "good_key_5678" in result
    assert used_keys == ["bad_key_1234", "good_key_5678"]
    assert pool.masked_keys() == ["bad_...1234", "good...5678"]


def test_api_endpoints_end_to_end(tmp_path: Path):
    settings = Settings(api_keys=["test_key_abcd1234"], data_dir=tmp_path)
    pool = KeyPool(
        keys=settings.api_keys,
        client_factory=lambda k: _FakeClient(k),
    )
    store = VectorStore(tmp_path)
    app = create_app(settings=settings, key_pool=pool, vector_store=store)
    client = app.test_client()

    # Index page returns 200 (either built React HTML or helpful build hint)
    home = client.get("/")
    assert home.status_code == 200

    # API overview endpoint
    api_info = client.get("/api")
    assert api_info.status_code == 200
    assert "endpoints" in api_info.get_json()

    # Health check
    health = client.get("/api/health").get_json()
    assert health["keys_configured"] is True
    assert health["key_count"] == 1

    # Ingest raw text
    ingest_res = client.post(
        "/api/documents/text",
        json={"title": "rules.md", "text": "Submit your demo video before 17:00 IST."},
    )
    assert ingest_res.status_code == 200
    doc_id = ingest_res.get_json()["ingested"][0]["doc_id"]

    # Chat endpoint
    chat_res = client.post(
        "/api/chat",
        json={"question": "When is the submission deadline?"},
    )
    assert chat_res.status_code == 200
    body = chat_res.get_json()
    assert "Grounded answer" in body["answer"]
    assert len(body["sources"]) == 1
    assert body["sources"][0]["filename"] == "rules.md"

    # Streaming chat endpoint
    stream_res = client.post("/api/chat/stream", json={"question": "Deadline?"})
    assert stream_res.status_code == 200
    stream_text = stream_res.get_data(as_text=True)
    assert '"type": "sources"' in stream_text
    assert '"type": "chunk"' in stream_text
    assert '"type": "done"' in stream_text

    # Delete document
    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    docs_after = client.get("/api/documents").get_json()
    assert docs_after["stats"]["document_count"] == 0


def test_transient_503_retry_and_model_fallback(tmp_path: Path):
    calls: list[str] = []

    class _OverloadedModels(_FakeModels):
        def generate_content(self, *, model: str, contents: str, config=None):
            calls.append(model)
            if model == "gemini-3.8-flash":
                raise RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand.")
            return SimpleNamespace(text=f"Fallback response from {model}")

    class _OverloadedClient:
        def __init__(self, key: str) -> None:
            self.models = _OverloadedModels(key=key)

    settings = Settings(
        api_keys=["test_key_1234"],
        generation_model="gemini-3.8-flash",
        fallback_models=["gemini-3.5-flash"],
        data_dir=tmp_path,
    )
    pool = KeyPool(
        keys=settings.api_keys,
        client_factory=lambda k: _OverloadedClient(k),
        retry_delays=(0.0, 0.0),
    )
    pipeline = RAGPipeline(settings=settings, key_pool=pool, vector_store=VectorStore(tmp_path))
    result = pipeline.query("Hello?")

    assert result["model"] == "gemini-3.5-flash"
    assert "Fallback response from gemini-3.5-flash" in result["answer"]
    # Retried primary model 3 times (1 initial + 2 retries) before falling back
    assert calls == [
        "gemini-3.8-flash",
        "gemini-3.8-flash",
        "gemini-3.8-flash",
        "gemini-3.5-flash",
    ]
