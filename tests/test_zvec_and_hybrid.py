"""Tests for zvec vector indexing, metadata filters, and RRF hybrid search."""

from __future__ import annotations

import math
from pathlib import Path

from one_memory.config import MemoryConfig, normalize_workspace_path
from one_memory.db import MemoryStore
from one_memory.search import hybrid_search
from one_memory.vector_store import ZvecVectorStore


class KeywordHashEmbedder:
    """Deterministic 8-dim semantic test embedder mapping topics onto orthogonal subspaces."""

    TOPICS = (
        ("oauth", "token", "login", "auth", "cookie", "session"),
        ("sqlite", "wal", "database", "fts5", "sql"),
        ("react", "tailwind", "css", "button", "ui"),
        ("docker", "container", "compose", "k8s"),
    )

    def _embed(self, text: str) -> list[float]:
        low = text.lower()
        vec = [0.05] * 8
        for idx, words in enumerate(self.TOPICS):
            if any(w in low for w in words):
                vec[idx * 2] += 1.0
                vec[idx * 2 + 1] += 0.5
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed(query)


def test_zvec_upsert_filter_delete_and_hybrid_search(tmp_path: Path, monkeypatch) -> None:
    gemini = tmp_path / ".gemini"
    ws_a = tmp_path / "repo's app"
    ws_b = tmp_path / "other app"
    ws_a.mkdir(parents=True)
    ws_b.mkdir(parents=True)

    monkeypatch.setenv("ONE_MEMORY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ONE_MEMORY_ENABLE_VECTORS", "true")
    cfg = MemoryConfig.load()
    embedder = KeywordHashEmbedder()
    vstore = ZvecVectorStore(cfg, embedder=embedder)
    assert vstore.available()

    with MemoryStore(cfg.db_path) as store:
        mem_auth = store.save_memory(
            "Refresh expired OAuth cookie before upstream API requests.",
            category="bugfix",
            scope="workspace",
            workspace_path=str(ws_a),
        )
        mem_db = store.save_memory(
            "Other repo stores audit events in Postgres.",
            category="architecture",
            scope="workspace",
            workspace_path=str(ws_b),
        )
        mem_global = store.save_memory(
            "Prefer SQLite WAL mode for local tools.",
            category="preference",
            scope="global",
        )

    written = vstore.upsert_items(
        [
            {
                "id": mem_auth["id"],
                "text": mem_auth["content"],
                "doc_kind": "memory",
                "scope": "workspace",
                "workspace_path": str(ws_a),
                "category": "bugfix",
                "source_id": mem_auth["id"],
            },
            {
                "id": mem_db["id"],
                "text": mem_db["content"],
                "doc_kind": "memory",
                "scope": "workspace",
                "workspace_path": str(ws_b),
                "category": "architecture",
                "source_id": mem_db["id"],
            },
            {
                "id": mem_global["id"],
                "text": mem_global["content"],
                "doc_kind": "memory",
                "scope": "global",
                "workspace_path": "",
                "category": "preference",
                "source_id": mem_global["id"],
            },
        ]
    )
    assert written == 3

    # Query with words ("login", "session") absent from mem_auth text ("OAuth", "cookie")
    hits = vstore.search("login session problem", workspace_path=str(ws_a), scope="all", topk=5)
    hit_ids = [h["id"] for h in hits]
    assert mem_auth["id"] in hit_ids
    assert mem_db["id"] not in hit_ids
    assert hits[0]["id"] == mem_auth["id"]
    assert hits[0]["similarity"] > 0.8

    # Delete removes from zvec
    vstore.delete_ids([mem_auth["id"]])
    hits_after = vstore.search("login session problem", workspace_path=str(ws_a), scope="all", topk=5)
    assert mem_auth["id"] not in [h["id"] for h in hits_after]

    # Re-insert and verify hybrid_search injects vector embedder path
    vstore.upsert_items(
        [
            {
                "id": mem_auth["id"],
                "text": mem_auth["content"],
                "doc_kind": "memory",
                "scope": "workspace",
                "workspace_path": str(ws_a),
                "category": "bugfix",
                "source_id": mem_auth["id"],
            }
        ]
    )
    monkeypatch.setattr("one_memory.search.ZvecVectorStore", lambda c: ZvecVectorStore(c, embedder=embedder))
    hybrid = hybrid_search(cfg, "login token issue", workspace_path=str(ws_a), use_vectors=True)
    assert hybrid["vector_search_used"] is True
    assert hybrid["memories"][0]["id"] == mem_auth["id"]
    assert normalize_workspace_path(hybrid["workspace_path"]) == normalize_workspace_path(str(ws_a))


def test_zvec_init_does_not_leak_to_stdout(tmp_path: Path, monkeypatch) -> None:
    """Ensure C++ zvec.init banner never leaks onto fd 1 (MCP stdio stdout)."""
    import subprocess, sys

    gemini = tmp_path / ".gemini"
    code = (
        "import one_memory.vector_store as vs; "
        "from one_memory.config import MemoryConfig; "
        "vs._ZVEC_INITIALIZED = False; "
        "v = vs.ZvecVectorStore(MemoryConfig.load()); "
        "v._init_zvec_logging()"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={
            "PATH": "/usr/bin:/bin",
            "ONE_MEMORY_GEMINI_HOME": str(gemini),
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout == ""


def test_zvec_subfolder_alignment_matryoshka_and_incremental_sync(tmp_path: Path, monkeypatch) -> None:
    from one_memory.importer import sync_pending_vectors
    from one_memory.vector_store import _truncate_and_normalize

    truncated = _truncate_and_normalize([3.0, 4.0, 99.0, 99.0], target_dim=2)
    assert len(truncated) == 2
    assert abs(truncated[0] - 0.6) < 1e-6 and abs(truncated[1] - 0.8) < 1e-6

    gemini = tmp_path / ".gemini"
    parent_ws = tmp_path / "non_git_workspace"
    sub_ws = parent_ws / "packages" / "api"
    sub_ws.mkdir(parents=True)

    monkeypatch.setenv("ONE_MEMORY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ONE_MEMORY_ENABLE_VECTORS", "true")
    cfg = MemoryConfig.load()
    embedder = KeywordHashEmbedder()
    vstore = ZvecVectorStore(cfg, embedder=embedder)

    # First index with SQLite only (simulates --no-vectors), then incrementally backfill vectors
    with MemoryStore(cfg.db_path) as store:
        m1 = store.save_memory(
            "Subfolder API relies on SQLite FTS5 indexing.",
            category="architecture",
            scope="workspace",
            workspace_path=str(sub_ws),
        )
        m2 = store.save_memory(
            "Later memory added after initial zvec creation.",
            category="bugfix",
            scope="workspace",
            workspace_path=str(sub_ws),
        )
        assert sync_pending_vectors(store, vstore, workspace_path=str(parent_ws)) == 2
        # Add a third memory after zvec_index already exists; sync_pending_vectors still detects it
        m3 = store.save_memory(
            "OAuth cookie refresh fixes login expiry.",
            category="bugfix",
            scope="workspace",
            workspace_path=str(sub_ws),
        )
        assert sync_pending_vectors(store, vstore, workspace_path=str(parent_ws)) == 1
        assert sync_pending_vectors(store, vstore, workspace_path=str(parent_ws)) == 0

    # Querying parent_ws must still match sub_ws memories via ws_tree LIKE prefix
    hits = vstore.search("login cookie problem", workspace_path=str(parent_ws), topk=5)
    assert m3["id"] in [h["id"] for h in hits]
    assert {m1["id"], m2["id"], m3["id"]}.issuperset({h["id"] for h in hits})


def _vector_item(doc_id: str, text: str, workspace: Path, *, scope: str = "workspace") -> dict:
    return {"id": doc_id, "text": text, "doc_kind": "memory", "scope": scope,
            "workspace_path": str(workspace), "category": "fact", "source_id": doc_id}


def _store_at(home: Path, monkeypatch) -> ZvecVectorStore:
    monkeypatch.setenv("ONE_MEMORY_GEMINI_HOME", str(home))
    monkeypatch.setenv("ONE_MEMORY_ENABLE_VECTORS", "true")
    return ZvecVectorStore(MemoryConfig.load(), embedder=KeywordHashEmbedder())


def test_merging_segments_keeps_results_deletions_and_workspace_filters(tmp_path: Path, monkeypatch) -> None:
    import one_memory.vector_store as vs

    ws_a, ws_b = tmp_path / "app a", tmp_path / "app b"
    texts = ["OAuth cookie refresh", "SQLite WAL checkpoint", "React button CSS", "Docker compose network",
             "login token expiry", "FTS5 database index", "Tailwind UI layout", "k8s container limits"]
    writes = [_vector_item(f"m{i}", text, ws_a if i % 2 else ws_b) for i, text in enumerate(texts)]
    writes.append(_vector_item("g0", "Prefer SQLite WAL for local tools.", tmp_path, scope="global"))

    def feed(store: ZvecVectorStore) -> None:
        for item in writes:  # one flush each, as the Stop hook writes
            assert store.upsert_items([item]) == 1
        store.delete_ids(["m1"])
        assert store.upsert_items([_vector_item("m9", "session cookie bug", ws_a)]) == 1

    monkeypatch.setattr(vs, "_COMPACT_AFTER_SEGMENT_FILES", 10**9)
    plain = _store_at(tmp_path / "plain", monkeypatch)
    feed(plain)
    monkeypatch.setattr(vs, "_COMPACT_AFTER_SEGMENT_FILES", 6)
    merged = _store_at(tmp_path / "merged", monkeypatch)
    feed(merged)

    assert "compacted_segment_files" not in plain._read_manifest()
    assert merged._read_manifest()["compacted_segment_files"] <= merged._segment_files()
    assert merged._segment_files() < plain._segment_files()
    assert merged.status()["segment_files"] == merged._segment_files()

    def ranked(store: ZvecVectorStore, query: str, **kw) -> list[tuple[float, str]]:
        # Every document fits in topk, so equal scores cannot change which ones return.
        return sorted((-h["similarity"], h["id"]) for h in store.search(query, topk=50, **kw))

    for query in ("login cookie problem", "sqlite database", "css button", "docker"):
        for kw in ({"workspace_path": str(ws_a), "scope": "workspace"}, {"workspace_path": str(ws_b), "scope": "workspace"},
                   {"workspace_path": str(ws_a), "scope": "all", "memory_topk": 50}, {"scope": "global"}):
            got = ranked(merged, query, **kw)
            assert got == ranked(plain, query, **kw)
            assert "m1" not in {doc_id for _, doc_id in got}
            if kw.get("scope") == "workspace":
                own = {item["id"] for item in writes + [_vector_item("m9", "", ws_a)]
                       if item["workspace_path"] == kw["workspace_path"]}
                assert {doc_id for _, doc_id in got} <= own


def test_hybrid_search_drops_vector_hits_sqlite_no_longer_allows(tmp_path: Path, monkeypatch) -> None:
    ws_a, ws_b = tmp_path / "app a", tmp_path / "app b"
    ws_a.mkdir()
    ws_b.mkdir()
    vstore = _store_at(tmp_path / ".gemini", monkeypatch)
    cfg = vstore.config
    with MemoryStore(cfg.db_path) as store:
        forgotten = store.save_memory("OAuth cookie refresh order.", scope="workspace", workspace_path=str(ws_a))
        moved = store.save_memory("Login token rotation rule.", scope="workspace", workspace_path=str(ws_b))
        kept = store.save_memory("Session cookie lifetime.", scope="workspace", workspace_path=str(ws_a))
        store.forget_memory(forgotten["id"])
    # The vectors still claim workspace a: a missed delete and stale metadata.
    vstore.upsert_items([_vector_item(m["id"], m["content"], ws_a) for m in (forgotten, moved, kept)])

    hits = hybrid_search(cfg, "login cookie auth", workspace_path=str(ws_a), scope="workspace",
                         limit=5, vector_store=vstore)
    assert hits["vector_search_used"] is True
    assert [m["id"] for m in hits["memories"]] == [kept["id"]]


def test_refused_write_is_repaired_by_one_merge(tmp_path: Path, monkeypatch) -> None:
    import pytest

    vstore = _store_at(tmp_path / ".gemini", monkeypatch)
    ws = tmp_path / "app"
    assert vstore.upsert_items([_vector_item("m0", "OAuth cookie refresh", ws)]) == 1
    real_ensure = vstore._ensure_collection

    class Refused:
        def ok(self) -> bool:
            return False

    class RefusingCollection:
        """Refuses inserts until optimize(), like an index whose merge was killed early.

        drops_next: the first insert after the merge is acknowledged but not kept,
        as zvec 0.8.1 does on such an index.
        """

        def __init__(self, col, *, heals: bool, drops_next: bool) -> None:
            self.col, self.heals, self.drops, self.merges = col, heals, drops_next, 0

        def upsert(self, docs):
            if not (self.heals and self.merges):
                return [Refused() for _ in docs]
            if self.drops:
                self.drops = False
                return [type("Ok", (), {"ok": lambda self: True})() for _ in docs]
            return self.col.upsert(docs)

        def optimize(self) -> None:
            self.merges += 1
            self.col.optimize()

        def __getattr__(self, name):
            return getattr(self.col, name)

    opened: list[RefusingCollection] = []

    def refusing(*, heals: bool, drops_next: bool = False):
        def ensure(zvec, dim, read_only=False):
            col = real_ensure(zvec, dim, read_only=read_only)
            if read_only:
                return col
            opened.append(RefusingCollection(col, heals=heals, drops_next=drops_next))
            return opened[-1]
        return ensure

    monkeypatch.setattr(vstore, "_ensure_collection", refusing(heals=True))
    assert vstore.upsert_items([_vector_item("m1", "login token expiry", ws)]) == 1
    assert opened[-1].merges == 1
    assert "compacted_segment_files" in vstore._read_manifest()

    monkeypatch.setattr(vstore, "_ensure_collection", refusing(heals=True, drops_next=True))
    assert vstore.upsert_items([_vector_item("m2", "session cookie bug", ws)]) == 1
    assert opened[-1].merges == 1

    monkeypatch.setattr(vstore, "_ensure_collection", refusing(heals=False))
    with pytest.raises(RuntimeError, match="remains pending"):
        vstore.upsert_items([_vector_item("m3", "auth cookie expiry", ws)])
    assert opened[-1].merges == 1

    monkeypatch.setattr(vstore, "_ensure_collection", real_ensure)
    found = {h["id"] for h in vstore.search("login cookie", workspace_path=str(ws), scope="workspace", topk=10)}
    assert found == {"m0", "m1", "m2"}


def test_open_read_only_handle_blocks_every_writer(tmp_path: Path, monkeypatch) -> None:
    """Why searches never keep the collection open between queries (zvec 0.8.1)."""
    import pytest

    vstore = _store_at(tmp_path / ".gemini", monkeypatch)
    ws = tmp_path / "app"
    assert vstore.upsert_items([_vector_item("m0", "OAuth cookie refresh", ws)]) == 1
    zvec = vstore._init_zvec_logging()
    held = vstore._ensure_collection(zvec, 8, read_only=True)
    try:
        with pytest.raises(RuntimeError, match="lock"):
            vstore.upsert_items([_vector_item("m1", "login token expiry", ws)])
    finally:
        held.close()
    assert vstore.upsert_items([_vector_item("m1", "login token expiry", ws)]) == 1
