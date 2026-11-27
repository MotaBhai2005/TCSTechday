"""Flask backend for the Gemini RAG competition boilerplate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
from pydantic import BaseModel, Field, ValidationError

from rag.config import DEFAULT_SYSTEM_PROMPT, KeyPool, Settings, get_settings
from rag.pipeline import RAGPipeline
from rag.vector_store import VectorStore

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"
SAMPLE_DOC_PATH = BASE_DIR / "sample_docs" / "competition_brief.md"
ALLOWED_ORIGINS = {"http://localhost:5173", "http://127.0.0.1:5173"}


class KeysPayload(BaseModel):
    keys: str = Field(..., description="One or more Gemini API keys separated by commas or newlines.")


class TextIngestPayload(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=1)
    chunk_size: int | None = Field(default=None, ge=100, le=8000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=2000)
    embedding_model: str | None = None


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatPayload(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)
    model: str | None = None
    embedding_model: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    system_prompt: str | None = None
    history: list[ChatTurn] = Field(default_factory=list)


def _error_status_code(exc: Exception) -> int:
    if isinstance(exc, (ValueError, ValidationError)):
        return 400
    if isinstance(exc, RuntimeError) and "no gemini api key" in str(exc).lower():
        return 400
    return 500


def _error_response(exc: Exception):
    return jsonify({"detail": str(exc)}), _error_status_code(exc)


def _parse_json(model_cls: type[BaseModel]) -> Any:
    raw = request.get_json(silent=True)
    if raw is None:
        raise ValueError("Invalid JSON request body.")
    return model_cls.model_validate(raw)


def create_app(
    settings: Settings | None = None,
    key_pool: KeyPool | None = None,
    vector_store: VectorStore | None = None,
) -> Flask:
    """Create and configure the Flask application."""
    cfg = settings or get_settings()
    pool = key_pool or KeyPool(cfg.api_keys)
    store = vector_store or VectorStore(cfg.data_dir)
    pipeline = RAGPipeline(settings=cfg, key_pool=pool, vector_store=store)

    application = Flask(__name__, static_folder=None)
    application.config["PIPELINE"] = pipeline

    @application.after_request
    def add_cors_headers(response):
        origin = request.headers.get("Origin")
        if origin in ALLOWED_ORIGINS:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return response

    @application.route("/", methods=["GET"])
    def serve_index():
        index_path = FRONTEND_DIST_DIR / "index.html"
        if not index_path.exists():
            return jsonify(
                {
                    "detail": (
                        "React build not found at frontend/dist. "
                        "Run 'cd frontend && npm install && npm run build' for production, "
                        "or run 'cd frontend && npm run dev' for the Vite dev server."
                    )
                }
            )
        return send_from_directory(FRONTEND_DIST_DIR, "index.html")

    @application.route("/assets/<path:filename>", methods=["GET"])
    def serve_assets(filename: str):
        assets_dir = FRONTEND_DIST_DIR / "assets"
        if not assets_dir.exists():
            return jsonify({"detail": "Assets not built."}), 404
        return send_from_directory(assets_dir, filename)

    @application.route("/api", methods=["GET"])
    def api_overview():
        return jsonify(
            {
                "name": "Gemini RAG Competition Boilerplate",
                "endpoints": [
                    "GET /api/health",
                    "POST /api/keys",
                    "GET /api/documents",
                    "POST /api/documents/upload",
                    "POST /api/documents/text",
                    "POST /api/documents/load-sample",
                    "DELETE /api/documents/<doc_id>",
                    "DELETE /api/documents",
                    "POST /api/chat",
                    "POST /api/chat/stream",
                ],
            }
        )

    @application.route("/api/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "status": "ok",
                "keys_configured": pool.has_keys,
                "key_count": pool.count(),
                "key_previews": pool.masked_keys(),
                "defaults": {
                    "generation_model": cfg.generation_model,
                    "embedding_model": cfg.embedding_model,
                    "chunk_size": cfg.chunk_size,
                    "chunk_overlap": cfg.chunk_overlap,
                    "top_k": cfg.top_k,
                    "temperature": cfg.temperature,
                    "system_prompt": DEFAULT_SYSTEM_PROMPT,
                },
                "store": store.stats(),
                "sample_available": SAMPLE_DOC_PATH.exists(),
            }
        )

    @application.route("/api/keys", methods=["POST"])
    def update_keys():
        try:
            payload = _parse_json(KeysPayload)
        except Exception as exc:
            return _error_response(exc)
        count = pool.set_keys(payload.keys)
        return jsonify(
            {
                "keys_configured": count > 0,
                "key_count": count,
                "key_previews": pool.masked_keys(),
            }
        )

    @application.route("/api/documents", methods=["GET"])
    def list_documents():
        return jsonify(
            {
                "documents": store.list_documents(),
                "stats": store.stats(),
            }
        )

    @application.route("/api/documents/upload", methods=["POST"])
    def upload_documents():
        uploads = request.files.getlist("files")
        if not uploads:
            return jsonify({"detail": "No files provided."}), 400

        chunk_size_raw = request.form.get("chunk_size")
        chunk_overlap_raw = request.form.get("chunk_overlap")
        embedding_model = request.form.get("embedding_model") or None
        chunk_size = int(chunk_size_raw) if chunk_size_raw else None
        chunk_overlap = int(chunk_overlap_raw) if chunk_overlap_raw else None

        ingested: list[dict] = []
        for upload in uploads:
            filename = upload.filename or "untitled.txt"
            raw_bytes = upload.read()
            if not raw_bytes:
                return jsonify({"detail": f"Uploaded file '{filename}' is empty."}), 400
            try:
                doc_info = pipeline.ingest_file(
                    filename=filename,
                    raw_bytes=raw_bytes,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    embedding_model=embedding_model,
                )
                ingested.append(doc_info)
            except Exception as exc:
                return _error_response(exc)

        return jsonify({"ingested": ingested, "stats": store.stats()})

    @application.route("/api/documents/text", methods=["POST"])
    def ingest_raw_text():
        try:
            payload = _parse_json(TextIngestPayload)
            doc_info = pipeline.ingest_text(
                text=payload.text,
                filename=payload.title.strip(),
                chunk_size=payload.chunk_size,
                chunk_overlap=payload.chunk_overlap,
                embedding_model=payload.embedding_model,
            )
            return jsonify({"ingested": [doc_info], "stats": store.stats()})
        except Exception as exc:
            return _error_response(exc)

    @application.route("/api/documents/load-sample", methods=["POST"])
    def load_sample_document():
        if not SAMPLE_DOC_PATH.exists():
            return jsonify({"detail": "Sample document not found."}), 404
        try:
            doc_info = pipeline.ingest_file(
                filename=SAMPLE_DOC_PATH.name,
                raw_bytes=SAMPLE_DOC_PATH.read_bytes(),
            )
            return jsonify({"ingested": [doc_info], "stats": store.stats()})
        except Exception as exc:
            return _error_response(exc)

    @application.route("/api/documents/<doc_id>", methods=["DELETE"])
    def delete_document(doc_id: str):
        if not store.delete_document(doc_id):
            return jsonify({"detail": f"Document '{doc_id}' not found."}), 404
        return jsonify({"deleted": doc_id, "stats": store.stats()})

    @application.route("/api/documents", methods=["DELETE"])
    def clear_documents():
        store.clear()
        return jsonify({"cleared": True, "stats": store.stats()})

    @application.route("/api/chat", methods=["POST"])
    def chat():
        try:
            payload = _parse_json(ChatPayload)
            history = [t.model_dump() for t in payload.history]
            result = pipeline.query(
                question=payload.question,
                top_k=payload.top_k,
                model=payload.model,
                embedding_model=payload.embedding_model,
                temperature=payload.temperature,
                system_prompt=payload.system_prompt,
                history=history,
            )
            return jsonify(result)
        except Exception as exc:
            return _error_response(exc)

    @application.route("/api/chat/stream", methods=["POST"])
    def chat_stream():
        try:
            payload = _parse_json(ChatPayload)
        except Exception as exc:
            return _error_response(exc)

        history = [t.model_dump() for t in payload.history]

        def event_generator():
            try:
                for event in pipeline.stream_query(
                    question=payload.question,
                    top_k=payload.top_k,
                    model=payload.model,
                    embedding_model=payload.embedding_model,
                    temperature=payload.temperature,
                    system_prompt=payload.system_prompt,
                    history=history,
                ):
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except Exception as exc:
                err = {"type": "error", "detail": str(exc)}
                yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"

        return Response(stream_with_context(event_generator()), mimetype="text/event-stream")

    return application


app = create_app()

if __name__ == "__main__":
    settings = get_settings()
    app.run(host=settings.host, port=settings.port, debug=True)
