"""Configuration and Gemini API key pool management."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, TypeVar

from dotenv import load_dotenv
from google import genai

T = TypeVar("T")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ENV_PATH = BASE_DIR / ".env"

if ENV_PATH.is_file():
    load_dotenv(dotenv_path=ENV_PATH)

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise, helpful AI assistant for a technical competition. "
    "Answer the user's question using the provided retrieved context. "
    "Cite sources inline like [Source: filename] when referencing facts from the context. "
    "If the context does not contain enough information to answer confidently, "
    "clearly state what is missing instead of inventing facts."
)


def _parse_key_string(raw: str | None) -> list[str]:
    if not raw:
        return []
    parts = [p.strip() for p in raw.replace("\n", ",").split(",")]
    seen: set[str] = set()
    keys: list[str] = []
    for key in parts:
        if key and key not in seen:
            seen.add(key)
            keys.append(key)
    return keys


@dataclass
class Settings:
    """Application configuration loaded from environment variables."""

    api_keys: list[str] = field(default_factory=list)
    generation_model: str = "gemini-2.5-flash"
    embedding_model: str = "gemini-embedding-001"
    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 5
    temperature: float = 0.2
    host: str = "127.0.0.1"
    port: int = 8000
    data_dir: Path = DATA_DIR


def get_settings() -> Settings:
    """Load settings from `.env` and OS environment."""
    keys: list[str] = []
    keys.extend(_parse_key_string(os.getenv("GEMINI_API_KEYS")))
    for single in _parse_key_string(os.getenv("GEMINI_API_KEY")):
        if single not in keys:
            keys.append(single)

    return Settings(
        api_keys=keys,
        generation_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
    )


def _is_retryable_key_error(exc: Exception) -> bool:
    """Return True if an exception looks like a rate-limit or auth/quota issue on one key."""
    msg = str(exc).lower()
    markers = (
        "429",
        "resource_exhausted",
        "quota",
        "rate limit",
        "api key not valid",
        "permission_denied",
        "403",
    )
    return any(m in msg for m in markers)


class KeyPool:
    """Thread-safe pool of Gemini API keys with round-robin selection and failover."""

    def __init__(
        self,
        keys: list[str] | None = None,
        client_factory: Callable[[str], genai.Client] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._keys: list[str] = list(keys or [])
        self._index = 0
        self._clients: dict[str, genai.Client] = {}
        self._client_factory = client_factory or (lambda k: genai.Client(api_key=k))

    @property
    def has_keys(self) -> bool:
        with self._lock:
            return len(self._keys) > 0

    def count(self) -> int:
        with self._lock:
            return len(self._keys)

    def masked_keys(self) -> list[str]:
        """Return safely masked previews (e.g. 'AIza...9xQp') for status display."""
        with self._lock:
            masked: list[str] = []
            for key in self._keys:
                if len(key) <= 8:
                    masked.append("*" * len(key))
                else:
                    masked.append(f"{key[:4]}...{key[-4:]}")
            return masked

    def set_keys(self, raw_or_list: str | list[str]) -> int:
        """Replace active API keys at runtime and clear cached clients."""
        parsed = (
            _parse_key_string(raw_or_list)
            if isinstance(raw_or_list, str)
            else _parse_key_string(",".join(raw_or_list))
        )
        with self._lock:
            self._keys = parsed
            self._index = 0
            self._clients.clear()
            return len(self._keys)

    def _get_client_for_key(self, key: str) -> genai.Client:
        client = self._clients.get(key)
        if client is None:
            client = self._client_factory(key)
            self._clients[key] = client
        return client

    def execute_with_rotation(self, fn: Callable[[genai.Client], T]) -> T:
        """Run `fn(client)` using round-robin key selection with failover across keys."""
        with self._lock:
            if not self._keys:
                raise RuntimeError(
                    "No Gemini API key configured. Set GEMINI_API_KEY in .env or add keys in the web UI."
                )
            start = self._index % len(self._keys)
            ordered_keys = self._keys[start:] + self._keys[:start]
            self._index = (start + 1) % len(self._keys)

        last_exc: Exception | None = None
        for key in ordered_keys:
            client = self._get_client_for_key(key)
            try:
                return fn(client)
            except Exception as exc:
                last_exc = exc
                if not _is_retryable_key_error(exc) or len(ordered_keys) == 1:
                    raise

        assert last_exc is not None
        raise last_exc
