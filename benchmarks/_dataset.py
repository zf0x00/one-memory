"""Shared synthetic corpus and query set for reproducible benchmarks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from one_memory.config import MemoryConfig
from one_memory.db import MemoryStore
from one_memory.vector_store import LocalEmbedder, ZvecVectorStore

BENCHMARK_CORPUS: list[dict[str, str]] = [
    {
        "key": "auth_cookie",
        "scope": "workspace",
        "category": "bugfix",
        "content": "Root cause was expired OAuth refresh cookie TTL; fixed by rotating credentials 5 minutes prior to expiration.",
    },
    {
        "key": "pg_tests",
        "scope": "workspace",
        "category": "convention",
        "content": "Integration suite runs against ephemeral testcontainers Postgres; never stub database transactions.",
    },
    {
        "key": "zvec_lock",
        "scope": "workspace",
        "category": "architecture",
        "content": "Serialize zvec HNSW write flushes via fcntl.flock while keeping SQLite WAL as the multi-writer source of truth.",
    },
    {
        "key": "vite_build",
        "scope": "workspace",
        "category": "architecture",
        "content": "Frontend bundle uses Vite 6 with Tailwind v4 CSS tokens compiled into dist/assets.",
    },
    {
        "key": "stripe_hmac",
        "scope": "workspace",
        "category": "bugfix",
        "content": "Webhook handler verifies raw request bytes using HMAC-SHA256 signature header X-Stripe-Sig.",
    },
    {
        "key": "rate_limit",
        "scope": "workspace",
        "category": "decision",
        "content": "API gateway enforces sliding window throttling of 120 requests per minute in Redis.",
    },
    {
        "key": "hooks_timeout",
        "scope": "workspace",
        "category": "fact",
        "content": "Antigravity executes lifecycle hooks synchronously so Stop spawns a detached worker to avoid blocking the UI.",
    },
    {
        "key": "k8s_probe",
        "scope": "workspace",
        "category": "bugfix",
        "content": "Readiness probe failed on /healthz because worker migrations blocked event loop startup.",
    },
    {
        "key": "python_style",
        "scope": "global",
        "category": "preference",
        "content": "Always format Python modules with ruff and keep functions small with early returns.",
    },
    {
        "key": "other_repo_noise",
        "scope": "other_workspace",
        "category": "architecture",
        "content": "Other unrelated project stores telemetry logs in ClickHouse.",
    },
]

BENCHMARK_QUERIES: list[dict[str, str]] = [
    {"kind": "exact", "query": "X-Stripe-Sig HMAC-SHA256", "expected": "stripe_hmac"},
    {"kind": "exact", "query": "fcntl.flock SQLite WAL", "expected": "zvec_lock"},
    {"kind": "exact", "query": "/healthz readiness probe", "expected": "k8s_probe"},
    {"kind": "exact", "query": "Vite 6 Tailwind v4", "expected": "vite_build"},
    {"kind": "exact", "query": "120 requests per minute Redis", "expected": "rate_limit"},
    {
        "kind": "paraphrase",
        "query": "why did users get logged out unexpectedly before session ended?",
        "expected": "auth_cookie",
    },
    {
        "kind": "paraphrase",
        "query": "how should we test SQL queries without faking database calls?",
        "expected": "pg_tests",
    },
    {
        "kind": "paraphrase",
        "query": "prevent concurrent write corruption across parallel processes",
        "expected": "zvec_lock",
    },
    {
        "kind": "paraphrase",
        "query": "why did the chat interface freeze when finishing a turn?",
        "expected": "hooks_timeout",
    },
    {
        "kind": "paraphrase",
        "query": "how do we check incoming payment provider callback authenticity?",
        "expected": "stripe_hmac",
    },
    {
        "kind": "paraphrase",
        "query": "where are CSS stylesheets bundled for browser delivery?",
        "expected": "vite_build",
    },
    {
        "kind": "paraphrase",
        "query": "what is our preferred coding linter and function style?",
        "expected": "python_style",
    },
]


def load_isolated_config(
    base_dir: Path,
    models_cache_dir: Path,
    *,
    overrides: dict[str, str] | None = None,
) -> MemoryConfig:
    """Create a MemoryConfig isolated to base_dir while reusing a shared model cache."""
    tracked_keys = {
        "ONE_MEMORY_GEMINI_HOME": str(base_dir / ".gemini"),
        "ONE_MEMORY_DIR": str(base_dir / ".gemini" / "memory"),
        "ONE_MEMORY_DB": str(base_dir / ".gemini" / "memory" / "memory.sqlite"),
        "ONE_MEMORY_ZVEC_DIR": str(base_dir / ".gemini" / "memory" / "zvec_index"),
        "ONE_MEMORY_RECALL_SOCK": str(base_dir / ".gemini" / "memory" / "recall.sock"),
        "ONE_MEMORY_MODELS_DIR": str(models_cache_dir),
        "ONE_MEMORY_ENABLE_VECTORS": "true",
    }
    if overrides:
        tracked_keys.update(overrides)

    previous = {k: os.environ.get(k) for k in tracked_keys}
    os.environ.update(tracked_keys)
    try:
        return MemoryConfig.load()
    finally:
        for k, old_val in previous.items():
            if old_val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_val


def seed_corpus(
    cfg: MemoryConfig,
    ws_main: Path,
    ws_other: Path,
    *,
    embedder: Any | None = None,
) -> tuple[ZvecVectorStore, dict[str, str]]:
    """Populate SQLite + zvec with BENCHMARK_CORPUS and return (vstore, id_to_key)."""
    resolved_embedder = embedder or LocalEmbedder(cfg.embed_model, cfg.models_cache_dir)
    vstore = ZvecVectorStore(cfg, embedder=resolved_embedder)
    id_to_key: dict[str, str] = {}
    vec_items: list[dict[str, Any]] = []

    with MemoryStore(cfg.db_path) as store:
        for item in BENCHMARK_CORPUS:
            ws = "" if item["scope"] == "global" else str(ws_other if item["scope"] == "other_workspace" else ws_main)
            scope = "global" if item["scope"] == "global" else "workspace"
            saved = store.save_memory(
                item["content"],
                category=item["category"],
                scope=scope,
                workspace_path=ws,
                source_type="explicit",
            )
            id_to_key[saved["id"]] = item["key"]
            vec_items.append(
                {
                    "id": saved["id"],
                    "text": saved["content"],
                    "doc_kind": "memory",
                    "scope": saved["scope"],
                    "workspace_path": saved["workspace_path"],
                    "repo_root": saved["repo_root"],
                    "category": saved["category"],
                    "source_id": saved["id"],
                }
            )
        vstore.upsert_items(vec_items)

    return vstore, id_to_key
