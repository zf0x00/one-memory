"""Local health reports and vector recovery. Never display conversation or memory text."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from typing import Any

from . import __version__
from .config import MemoryConfig, find_git_root, normalize_workspace_path
from .db import _workspace_sql_filter
from .hooks import _query_warm_recall_socket
from .quality import command_key, is_example
from .transcript import indexed_chunks
from .vector_store import ZvecVectorStore


def _expected_ids(db: sqlite3.Connection, workspace: str = "") -> dict[str, list[str]]:
    ws = normalize_workspace_path(workspace)
    scope, params = _workspace_sql_filter(ws, find_git_root(ws) if ws else "")
    chunks = []
    for cid, step, content in db.execute(
        "SELECT conversation_id, step_index, content FROM turns WHERE length(content)>=40 AND " + scope, params
    ):
        if not content.startswith("Tool actions on:"):
            chunks.extend(f"turn:{cid}:{step}:{n}" for n, _ in enumerate(indexed_chunks(content)))
    return {
        "memories": [r[0] for r in db.execute(
            f"SELECT id FROM memories WHERE status='active' AND (scope='global' OR {scope})", params
        )],
        "sessions": ["sess:" + r[0] for r in db.execute(
            "SELECT conversation_id FROM sessions WHERE summary!='' AND " + scope, params
        )],
        "turn_chunks": chunks,
    }


def diagnostics(config: MemoryConfig, *, verify_vectors: bool = False) -> dict[str, Any]:
    report: dict[str, Any] = {"version": __version__, "db_path": str(config.db_path)}
    if not config.db_path.is_file():
        return {**report, "error": "Database does not exist"}
    try:
        with closing(sqlite3.connect(config.db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")

            def scalar(sql: str) -> Any:
                return db.execute(sql).fetchone()[0]

            report["sqlite_quick_check"] = scalar("PRAGMA quick_check(1)")
            report["active_memories"] = scalar("SELECT count(*) FROM memories WHERE status='active'")
            report["workspaces"] = scalar(
                "SELECT count(DISTINCT workspace_path) FROM sessions WHERE workspace_path != ''"
            )
            report["sessions_by_app"] = dict(db.execute("SELECT source_app, count(*) FROM sessions GROUP BY 1"))
            report["turns"] = scalar("SELECT count(*) FROM turns")
            report["last_import_at"] = scalar("SELECT max(value) FROM meta WHERE key='last_import_at'")
            audit = scalar("SELECT max(value) FROM meta WHERE key='vector_audit'")
            if audit:
                report["last_background_audit"] = json.loads(audit)
            report["pending_vectors"] = {
                "memories": scalar("SELECT count(*) FROM memories WHERE status='active' AND vector_synced=0"),
                "sessions": scalar("SELECT count(*) FROM sessions WHERE summary != '' AND vector_synced=0"),
                "eligible_turns": scalar(
                    "SELECT count(*) FROM turns WHERE vector_synced=0 AND length(content)>=40 "
                    "AND substr(content, 1, 16) != 'Tool actions on:'"
                ),
            }
            examples = duplicates = 0
            seen = set()
            for row in db.execute(
                "SELECT id, content, workspace_path, source_type FROM memories "
                "WHERE source_type='auto_stop' AND status='active' ORDER BY updated_at DESC, id"
            ):
                if is_example(row["content"]):
                    examples += 1
                key = command_key(dict(row))
                if key:
                    if key in seen:
                        duplicates += 1
                    seen.add(key)
            report["filtered_examples"] = examples
            report["duplicate_commands"] = duplicates
            if verify_vectors:
                expected = _expected_ids(db)
    except sqlite3.Error as exc:
        return {**report, "error": str(exc)}
    # Empty requests bypass retrieval, leaving access counters untouched.
    ping = _query_warm_recall_socket(config, query="", workspace_path="", exclude_conversation_id="")
    report["warm_recall"] = {
        "responding": ping is not None,
        "server_version": (ping or {}).get("server_version"),
        **({"version_mismatch": True} if ping and ping.get("server_version") != __version__ else {}),
    }
    vector = ZvecVectorStore(config)
    report["vector"] = {**vector.status(), "needs_rebuild": vector.needs_rebuild()}
    if verify_vectors:
        report["expected_vectors"] = {kind: len(ids) for kind, ids in expected.items()}
        try:
            report["missing_vectors"] = vector.count_missing(expected)
        except (RuntimeError, OSError, ValueError) as exc:
            report["error"] = str(exc)
    return report


def audit_vectors(config: MemoryConfig, vector: ZvecVectorStore, workspace: str) -> dict[str, list[str]]:
    """Take a consistent SQLite snapshot, releasing it before locking the vector index."""
    with closing(sqlite3.connect(config.db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        expected = _expected_ids(db, workspace)
    return vector.missing_ids(expected)


def requeue_missing(db: sqlite3.Connection, missing: dict[str, list[str]]) -> dict[str, int]:
    """Commit missing source rows to the retry queue before any embedding work."""
    # Conversation IDs can contain colons. Several chunks can refer to one turn.
    turns = set()
    for key in missing["turn_chunks"]:
        cid, step, _ = key.removeprefix("turn:").rsplit(":", 2)
        turns.add((cid, int(step)))
    with db:
        memories = db.executemany(
            "UPDATE memories SET vector_synced=0 WHERE id=? AND status='active' AND vector_synced=1",
            [(key,) for key in missing["memories"]],
        ).rowcount
        sessions = db.executemany(
            "UPDATE sessions SET vector_synced=0 WHERE conversation_id=? AND summary!='' AND vector_synced=1",
            [(key.removeprefix("sess:"),) for key in missing["sessions"]],
        ).rowcount
        turn_count = db.executemany(
            "UPDATE turns SET vector_synced=0 WHERE conversation_id=? AND step_index=? AND vector_synced=1",
            turns,
        ).rowcount
    return {"memories": memories, "sessions": sessions, "turns": turn_count}


def background_audit(config: MemoryConfig) -> None:
    """Record counts only. Never run embeddings or repairs from an unattended check."""
    from .db import MemoryStore, utc_now_iso

    try:
        missing = audit_vectors(config, ZvecVectorStore(config), "")
        result = {"missing": {kind: len(ids) for kind, ids in missing.items()}}
    except (RuntimeError, sqlite3.Error, OSError, ValueError):
        result = {"error": "Verification unavailable"}
    if config.db_path.is_file():
        with MemoryStore(config.db_path) as store:
            store.set_meta("vector_audit", json.dumps({"checked_at": utc_now_iso(), **result}))
