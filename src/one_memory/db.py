"""SQLite FTS5 persistence layer for OneMemory workspace and global memory."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from .config import (
    clean_file_list,
    find_git_root,
    normalize_workspace_path,
    workspace_family_match,
)
from .quality import priority, visible_memories

SCHEMA_VERSION = 5
VALID_CATEGORIES = (
    "fact",
    "decision",
    "preference",
    "bugfix",
    "architecture",
    "convention",
    "todo",
)
VALID_SCOPES = ("workspace", "global")

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_FTS_STOP_WORDS = {
    "a", "about", "all", "am", "an", "and", "any", "are", "as", "at", "be", "been",
    "being", "but", "by", "can", "could", "did", "do", "does", "doing", "don", "dont",
    "for", "from", "get", "got", "had", "has", "have", "having", "he", "her", "here",
    "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just",
    "like", "make", "may", "me", "more", "most", "my", "near", "no", "not", "now",
    "of", "on", "only", "or", "other", "our", "ours", "out", "over", "please", "put",
    "same", "see", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "then", "there", "these", "they", "this", "those",
    "to", "too", "up", "us", "use", "used", "using", "very", "want", "was", "we",
    "were", "what", "when", "where", "which", "who", "whom", "why", "will", "with",
    "would", "you", "your", "yours",
}


def utc_now_iso() -> str:
    """Return current UTC time in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def normalize_content_key(content: str) -> str:
    """Collapse whitespace and case for content deduplication."""
    return re.sub(r"\s+", " ", content.strip().lower())


def content_hash(scope: str, workspace_path: str, content: str) -> str:
    """Compute a deterministic digest for deduplicating identical facts."""
    payload = f"{scope}|{workspace_path}|{normalize_content_key(content)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def recency_boost(iso_timestamp: str, half_life_days: float = 30.0) -> float:
    """Return a smooth exponential recency bonus in [0.0, 0.35]."""
    if not iso_timestamp or half_life_days <= 0:
        return 0.0
    try:
        ts = iso_timestamp.strip().replace("Z", "+00:00")
        if " " in ts and "T" not in ts:
            ts = ts.replace(" ", "T", 1)
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age_days = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0)
        return round(0.35 * (0.5 ** (age_days / half_life_days)), 4)
    except ValueError:
        return 0.0


def _expand_identifier_tokens(tok: str) -> list[str]:
    """Split CamelCase and snake_case identifiers into extra sub-tokens."""
    parts: list[str] = [tok]
    for sub in tok.split("_"):
        if sub and sub.lower() != tok.lower():
            parts.append(sub)
        for camel in _CAMEL_SPLIT_RE.split(sub):
            if camel and camel.lower() != tok.lower():
                parts.append(camel)
    return parts


def build_fts_query(raw_query: str, joiner: str = "AND") -> str:
    """Sanitize arbitrary natural-language text into a safe FTS5 match expression."""
    raw_tokens = _TOKEN_RE.findall(raw_query)
    if joiner == "OR":
        expanded: list[str] = []
        for tok in raw_tokens:
            expanded.extend(_expand_identifier_tokens(tok))
        raw_tokens = expanded
    tokens = [
        tok for tok in raw_tokens
        if tok.lower() not in _FTS_STOP_WORDS
    ]
    if not tokens:
        return ""
    filtered = [tok for tok in tokens if len(tok) >= 2] or tokens
    seen: set[str] = set()
    unique: list[str] = []
    for tok in filtered[:14]:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            unique.append(f'"{tok}"')
    op = f" {joiner} "
    return op.join(unique)


def _matched_excerpt(content: str, marked: str) -> str:
    """Keep the first highlighted term inside the hook's 220-character preview."""
    if len(content) <= 220:
        return content
    first = marked.find("\x01")
    if first < 0:
        return content[:500]
    clean = marked.replace("\x01", "")
    return ("…" + clean[first - 75:] if first > 100 else clean)[:500]


def _workspace_sql_filter(norm_ws: str, repo_root: str, prefix: str = "") -> tuple[str, list[Any]]:
    """Build a parameterized SQL WHERE clause matching exact, subfolder, or shared git repo."""
    if not norm_ws:
        return "1=1", []
    like_prefix = norm_ws.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "/%"
    parts = [f"{prefix}workspace_path = ?", f"{prefix}workspace_path LIKE ? ESCAPE '\\'"]
    params: list[Any] = [norm_ws, like_prefix]
    if repo_root:
        parts.extend([f"{prefix}workspace_path = ?", f"{prefix}repo_root = ?"])
        params.extend([repo_root, repo_root])
    return "(" + " OR ".join(parts) + ")", params


class MemoryStore:
    """Local SQLite + FTS5 store for distilled memories, session summaries, and turns."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self.conn.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                scope TEXT NOT NULL CHECK(scope IN ('workspace', 'global')),
                workspace_path TEXT NOT NULL DEFAULT '',
                repo_root TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT 'fact',
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                source_conversation_id TEXT NOT NULL DEFAULT '',
                source_type TEXT NOT NULL DEFAULT 'explicit',
                source_app TEXT NOT NULL DEFAULT 'antigravity',
                tags_json TEXT NOT NULL DEFAULT '[]',
                confidence REAL NOT NULL DEFAULT 1.0,
                status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active', 'superseded', 'deleted')),
                superseded_by TEXT NOT NULL DEFAULT '',
                access_count INTEGER NOT NULL DEFAULT 0,
                vector_synced INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_accessed_at TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS observations (
                memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                app TEXT NOT NULL, conversation TEXT NOT NULL, source TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                PRIMARY KEY(memory_id, app, conversation, source)
            );

            CREATE INDEX IF NOT EXISTS idx_memories_scope_ws_status
                ON memories(scope, workspace_path, status, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_memories_hash
                ON memories(content_hash, status);

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                memory_id UNINDEXED,
                workspace_path UNINDEXED,
                category UNINDEXED,
                content,
                tags,
                tokenize = 'unicode61 remove_diacritics 2',
                prefix = '1 2 3'
            );

            CREATE TABLE IF NOT EXISTS sessions (
                conversation_id TEXT PRIMARY KEY,
                source_app TEXT NOT NULL DEFAULT 'antigravity',
                workspace_path TEXT NOT NULL DEFAULT '',
                repo_root TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                user_goal TEXT NOT NULL DEFAULT '',
                key_outcomes TEXT NOT NULL DEFAULT '',
                files_touched_json TEXT NOT NULL DEFAULT '[]',
                transcript_path TEXT NOT NULL DEFAULT '',
                step_count INTEGER NOT NULL DEFAULT 0,
                last_indexed_step INTEGER NOT NULL DEFAULT -1,
                parent_conversation_id TEXT NOT NULL DEFAULT '',
                nesting_depth INTEGER NOT NULL DEFAULT 0,
                vector_synced INTEGER NOT NULL DEFAULT 0,
                last_modified_at TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_ws_modified
                ON sessions(workspace_path, last_modified_at DESC);

            CREATE VIRTUAL TABLE IF NOT EXISTS sessions_fts USING fts5(
                conversation_id UNINDEXED,
                workspace_path UNINDEXED,
                title,
                user_goal,
                summary,
                key_outcomes,
                files_text,
                tokenize = 'unicode61 remove_diacritics 2',
                prefix = '1 2 3'
            );

            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                step_index INTEGER NOT NULL,
                role TEXT NOT NULL,
                workspace_path TEXT NOT NULL DEFAULT '',
                repo_root TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                files_json TEXT NOT NULL DEFAULT '[]',
                vector_synced INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT '',
                UNIQUE(conversation_id, step_index)
            );

            CREATE INDEX IF NOT EXISTS idx_turns_ws_conv
                ON turns(workspace_path, conversation_id, step_index);

            CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
                turn_id UNINDEXED,
                conversation_id UNINDEXED,
                workspace_path UNINDEXED,
                role UNINDEXED,
                content,
                files_text,
                tokenize = 'unicode61 remove_diacritics 2',
                prefix = '1 2 3'
            );

            CREATE TABLE IF NOT EXISTS task_updates (
                id TEXT PRIMARY KEY,
                project TEXT NOT NULL,
                text TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending','in_progress','completed')),
                source_app TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_task_project ON task_updates(project, updated_at DESC);

            CREATE TABLE IF NOT EXISTS hook_state (
                conversation_id TEXT PRIMARY KEY,
                session_started_at TEXT NOT NULL DEFAULT '',
                last_prompt_hash TEXT NOT NULL DEFAULT '',
                injected_ids_json TEXT NOT NULL DEFAULT '[]',
                updated_at TEXT NOT NULL DEFAULT ''
            );
            """
        )
        self._ensure_column("memories", "feedback", "TEXT NOT NULL DEFAULT ''")
        self._ensure_column("memories", "separate", "INTEGER NOT NULL DEFAULT 0")
        self._ensure_column("memories", "vector_synced", "INTEGER NOT NULL DEFAULT 0")
        self._ensure_column("memories", "source_app", "TEXT NOT NULL DEFAULT 'antigravity'")
        self._ensure_column("sessions", "parent_conversation_id", "TEXT NOT NULL DEFAULT ''")
        self._ensure_column("sessions", "nesting_depth", "INTEGER NOT NULL DEFAULT 0")
        self._ensure_column("sessions", "plan_json", "TEXT NOT NULL DEFAULT ''")
        self._ensure_column("sessions", "plan_at", "TEXT NOT NULL DEFAULT ''")
        self._ensure_column("sessions", "task_mtime_ns", "INTEGER NOT NULL DEFAULT 0")
        self._ensure_column("sessions", "open_tasks", "TEXT NOT NULL DEFAULT ''")
        self._ensure_column("sessions", "transcript_size", "INTEGER NOT NULL DEFAULT 0")
        self._ensure_column("sessions", "transcript_mtime_ns", "INTEGER NOT NULL DEFAULT 0")
        self._ensure_column("sessions", "vector_synced", "INTEGER NOT NULL DEFAULT 0")
        self._ensure_column("turns", "vector_synced", "INTEGER NOT NULL DEFAULT 0")
        prev_version_row = self.conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()
        prev_version = int(prev_version_row["value"]) if prev_version_row else 0
        if prev_version < 3:
            self._migrate_sanitize_file_paths()
        migrated_wt_row = self.conn.execute(
            "SELECT value FROM meta WHERE key = 'worktree_roots_migrated'"
        ).fetchone()
        if not migrated_wt_row:
            self._migrate_worktree_repo_roots()
            self.conn.execute(
                "INSERT INTO meta(key, value) VALUES('worktree_roots_migrated', '1') "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
            )
        if prev_version < 5:
            self.conn.execute(
                "INSERT OR IGNORE INTO observations SELECT id, source_app, source_conversation_id, "
                "source_type, created_at FROM memories WHERE status != 'deleted'"
            )
        if prev_version < SCHEMA_VERSION:
            self.conn.execute(
                "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(SCHEMA_VERSION),),
            )
        self.conn.commit()

    def _migrate_worktree_repo_roots(self) -> None:
        """Align repo_root for stored git worktrees with their canonical main repository root."""
        for table, pk_col in (("memories", "id"), ("sessions", "conversation_id"), ("turns", "id")):
            rows = self.conn.execute(
                f"SELECT DISTINCT workspace_path, repo_root FROM {table} WHERE workspace_path != ''"
            ).fetchall()
            for row in rows:
                ws = str(row["workspace_path"] or "")
                old_root = str(row["repo_root"] or "")
                if not ws or "/.claude/worktrees/" not in ws and "/worktrees/" not in ws:
                    dot_git = Path(ws) / ".git"
                    if not dot_git.is_file():
                        continue
                new_root = find_git_root(ws)
                if new_root and new_root != old_root:
                    if table in ("memories", "sessions"):
                        self.conn.execute(
                            f"UPDATE {table} SET repo_root = ?, vector_synced = 0 WHERE workspace_path = ?",
                            (new_root, ws),
                        )
                    else:
                        self.conn.execute(
                            f"UPDATE {table} SET repo_root = ?, vector_synced = 0 WHERE workspace_path = ?",
                            (new_root, ws),
                        )

    def _migrate_sanitize_file_paths(self) -> None:
        """One-time cleanup for URL-encoded or punctuated paths in sessions and turns."""
        sess_rows = self.conn.execute(
            "SELECT conversation_id, workspace_path, title, user_goal, summary, key_outcomes, files_touched_json "
            "FROM sessions WHERE files_touched_json != '[]'"
        ).fetchall()
        for row in sess_rows:
            try:
                orig = json.loads(row["files_touched_json"] or "[]")
            except json.JSONDecodeError:
                orig = []
            if not isinstance(orig, list):
                continue
            cleaned = clean_file_list([str(item) for item in orig], limit=40)
            if cleaned != orig:
                cid = row["conversation_id"]
                self.conn.execute(
                    "UPDATE sessions SET files_touched_json = ? WHERE conversation_id = ?",
                    (json.dumps(cleaned), cid),
                )
                self.conn.execute("DELETE FROM sessions_fts WHERE conversation_id = ?", (cid,))
                self.conn.execute(
                    "INSERT INTO sessions_fts("
                    "conversation_id, workspace_path, title, user_goal, summary, key_outcomes, files_text"
                    ") VALUES(?, ?, ?, ?, ?, ?, ?)",
                    (
                        cid,
                        row["workspace_path"],
                        row["title"],
                        row["user_goal"],
                        row["summary"],
                        row["key_outcomes"],
                        " ".join(cleaned),
                    ),
                )

        turn_rows = self.conn.execute(
            "SELECT id, conversation_id, workspace_path, role, content, files_json "
            "FROM turns WHERE files_json != '[]'"
        ).fetchall()
        for row in turn_rows:
            try:
                orig = json.loads(row["files_json"] or "[]")
            except json.JSONDecodeError:
                orig = []
            if not isinstance(orig, list):
                continue
            cleaned = clean_file_list([str(item) for item in orig], limit=25)
            if cleaned != orig:
                tid = int(row["id"])
                self.conn.execute(
                    "UPDATE turns SET files_json = ? WHERE id = ?",
                    (json.dumps(cleaned), tid),
                )
                self.conn.execute("DELETE FROM turns_fts WHERE turn_id = ?", (tid,))
                self.conn.execute(
                    "INSERT INTO turns_fts(turn_id, conversation_id, workspace_path, role, content, files_text) "
                    "VALUES(?, ?, ?, ?, ?, ?)",
                    (
                        tid,
                        row["conversation_id"],
                        row["workspace_path"],
                        row["role"],
                        row["content"],
                        " ".join(cleaned),
                    ),
                )

    def _ensure_column(self, table: str, column: str, col_def: str) -> None:
        cols = {
            row["name"]
            for row in self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in cols:
            try:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")
            except sqlite3.OperationalError:
                # Concurrent harnesses can upgrade the same database on startup.
                if column not in {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}:
                    raise

    def get_meta(self, key: str, default: str = "") -> str:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default

    def last_workspace_import(self, workspace_path: str) -> str:
        """An import of a different project cannot satisfy this project's refresh."""
        return max(self.get_meta("full_import_at"), self.get_meta(f"workspace_import:{workspace_path}"))

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        self.conn.commit()

    def _sync_memory_fts(
        self, memory_id: str, workspace_path: str, category: str, content: str, tags: list[str], active: bool
    ) -> None:
        self.conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (memory_id,))
        if active:
            self.conn.execute(
                "INSERT INTO memories_fts(memory_id, workspace_path, category, content, tags) "
                "VALUES(?, ?, ?, ?, ?)",
                (memory_id, workspace_path, category, content, " ".join(tags)),
            )

    def save_memory(
        self,
        content: str,
        *,
        category: str = "fact",
        scope: str = "workspace",
        workspace_path: str = "",
        source_conversation_id: str = "",
        source_type: str = "explicit",
        source_app: str = "antigravity",
        tags: Optional[list[str]] = None,
        confidence: float = 1.0,
        replaces_id: str = "",
        updated_at: str = "",
    ) -> dict[str, Any]:
        """Insert or deduplicate an atomic memory, optionally superseding an older one."""
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Memory content cannot be empty")
        norm_scope = scope if scope in VALID_SCOPES else "workspace"
        norm_cat = category if category in VALID_CATEGORIES else "fact"
        norm_app = (source_app or "antigravity").strip() or "antigravity"
        norm_ws = "" if norm_scope == "global" else normalize_workspace_path(workspace_path)
        if norm_scope == "workspace" and not norm_ws:
            norm_scope = "global"
        repo_root = find_git_root(norm_ws) if norm_ws else ""
        tag_list = sorted({str(t).strip() for t in (tags or []) if str(t).strip()})
        digest = content_hash(norm_scope, norm_ws, cleaned)
        now = updated_at or utc_now_iso()

        # Serialize the active-row check and replacement so concurrent clients
        # cannot fork one decision into two active successors.
        with self.conn:
            if not self.conn.in_transaction:
                self.conn.execute("BEGIN IMMEDIATE")
            if replaces_id:
                prior = self.conn.execute(
                    "SELECT * FROM memories WHERE id = ? AND status = 'active'", (replaces_id,)
                ).fetchone()
                if not prior or prior["scope"] != norm_scope or (
                    prior["workspace_path"] != norm_ws and not (repo_root and repo_root == prior["repo_root"])
                ):
                    raise ValueError("Replacement requires an active memory in this project and scope")
                if prior["category"] == "decision" and norm_cat == "fact":
                    norm_cat = "decision"

            existing = self.conn.execute(
                "SELECT * FROM memories WHERE content_hash = ? AND status = 'active' LIMIT 1",
                (digest,),
            ).fetchone()
            if not existing and source_type == "auto_stop":
                old = self.conn.execute(
                    "SELECT * FROM memories WHERE content_hash = ? AND status = 'superseded' "
                    "AND category = 'decision' LIMIT 1", (digest,),
                ).fetchone()
                if old:
                    return {**self._memory_row_to_dict(old), "deduplicated": True}

            if existing:
                mem_id = existing["id"]
                tag_list = sorted(set(json.loads(existing["tags_json"] or "[]")) | set(tag_list))
                promote = source_type == "explicit" and existing["source_type"] != "explicit"
                if norm_cat != "decision" or source_type != "explicit":
                    norm_cat = existing["category"]
                self.conn.execute(
                    "UPDATE memories SET tags_json = ?, confidence = ?, updated_at = ?, "
                    "source_type = ?, source_app = ?, source_conversation_id = ?, "
                    "vector_synced = CASE WHEN category != ? THEN 0 ELSE vector_synced END, category = ? "
                    "WHERE id = ?",
                    (json.dumps(tag_list), max(float(existing["confidence"]), float(confidence)), now,
                     source_type if promote else existing["source_type"],
                     norm_app if promote else existing["source_app"],
                     source_conversation_id if promote else existing["source_conversation_id"],
                     norm_cat, norm_cat, mem_id),
                )
                cleaned = existing["content"]
            else:
                mem_id = f"mem_{uuid.uuid4().hex[:12]}"
                self.conn.execute(
                    """
                    INSERT INTO memories(
                        id, scope, workspace_path, repo_root, category, content, content_hash,
                        source_conversation_id, source_type, source_app, tags_json, confidence,
                        created_at, updated_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (mem_id, norm_scope, norm_ws, repo_root, norm_cat, cleaned, digest,
                     source_conversation_id, source_type, norm_app, json.dumps(tag_list),
                     float(confidence), now, now),
                )
            self.conn.execute(
                "INSERT OR IGNORE INTO observations VALUES(?,?,?,?,?)",
                (mem_id, norm_app, source_conversation_id, source_type, now),
            )
            self._sync_memory_fts(mem_id, norm_ws, norm_cat, cleaned, tag_list, True)
            if replaces_id and replaces_id != mem_id:
                self.conn.execute(
                    "UPDATE memories SET status = 'superseded', superseded_by = ?, updated_at = ? "
                    "WHERE id = ? AND status = 'active'",
                    (mem_id, now, replaces_id),
                )
                self.conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (replaces_id,))
            row = self.conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
            return {**self._memory_row_to_dict(row), "deduplicated": existing is not None}

    def forget_memory(self, memory_id: str, reason: str = "") -> dict[str, Any]:
        """Soft-delete an active memory and remove it from FTS search."""
        now = utc_now_iso()
        cur = self.conn.execute(
            "UPDATE memories SET status = 'deleted', updated_at = ? WHERE id = ? AND status != 'deleted'",
            (now, memory_id),
        )
        self.conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (memory_id,))
        self.conn.commit()
        return {
            "id": memory_id,
            "deleted": cur.rowcount > 0,
            "reason": reason,
        }

    def list_memories(
        self,
        *,
        workspace_path: str = "",
        scope: str = "all",
        category: str = "",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List active memories filtered by workspace/global scope and ordered by relevance."""
        norm_ws = normalize_workspace_path(workspace_path)
        repo_root = find_git_root(norm_ws) if norm_ws else ""
        clauses = ["status = 'active'", "feedback != 'incorrect'"]
        params: list[Any] = []
        if category:
            clauses.append("category = ?")
            params.append(category)

        if scope == "global":
            clauses.append("scope = 'global'")
        elif scope == "workspace":
            if not norm_ws:
                return []
            ws_sql, ws_params = _workspace_sql_filter(norm_ws, repo_root)
            clauses.append("scope = 'workspace'")
            clauses.append(ws_sql)
            params.extend(ws_params)
        elif norm_ws:
            ws_sql, ws_params = _workspace_sql_filter(norm_ws, repo_root)
            clauses.append(f"(scope = 'global' OR (scope = 'workspace' AND {ws_sql}))")
            params.extend(ws_params)
        else:
            clauses.append("scope = 'global'")

        sql = f"SELECT * FROM memories WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC LIMIT ?"
        params.append(max(limit * 4, 200))
        rows = self.conn.execute(sql, params).fetchall()

        scored: list[tuple[int, float, str, dict[str, Any]]] = []
        for row in rows:
            item = self._memory_row_to_dict(row)
            if item["scope"] == "global":
                ws_rank = 1 if scope != "workspace" else 0
            else:
                ws_rank = workspace_family_match(
                    item["workspace_path"], norm_ws, item["repo_root"], repo_root
                )
            if scope == "workspace" and ws_rank == 0:
                continue
            if norm_ws and item["scope"] == "workspace" and ws_rank == 0:
                continue
            scored.append((ws_rank, item["confidence"] + 50 * sum(priority(item).values()), item["updated_at"], item))

        scored.sort(key=lambda entry: (entry[0], entry[1], entry[2]), reverse=True)
        return visible_memories(entry[3] for entry in scored)[:limit]

    def upsert_session(
        self,
        *,
        conversation_id: str,
        source_app: str,
        workspace_path: str,
        title: str,
        summary: str,
        user_goal: str,
        key_outcomes: str,
        files_touched: list[str],
        transcript_path: str,
        step_count: int,
        last_indexed_step: int,
        last_modified_at: str,
        created_at: str,
        parent_conversation_id: str = "",
        nesting_depth: int = 0,
        open_tasks: str = "",
        plan: list[dict[str, str]] | None = None,
        plan_at: str = "",
        task_mtime_ns: int = 0,
        transcript_size: int = 0,
        transcript_mtime_ns: int = 0,
    ) -> None:
        """Insert or update a conversation session summary and its FTS row."""
        norm_ws = normalize_workspace_path(workspace_path)
        repo_root = find_git_root(norm_ws) if norm_ws else ""
        files_unique = clean_file_list(files_touched, limit=40)
        files_json = json.dumps(files_unique)
        files_text = " ".join(files_unique)

        self.conn.execute(
            """
            INSERT INTO sessions(
                conversation_id, source_app, workspace_path, repo_root, title,
                summary, user_goal, key_outcomes, files_touched_json, transcript_path,
                step_count, last_indexed_step, parent_conversation_id, nesting_depth,
                open_tasks, plan_json, plan_at, task_mtime_ns, transcript_size, transcript_mtime_ns, vector_synced, last_modified_at, created_at
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
                source_app = excluded.source_app,
                workspace_path = CASE WHEN excluded.workspace_path != '' THEN excluded.workspace_path ELSE sessions.workspace_path END,
                repo_root = CASE WHEN excluded.repo_root != '' THEN excluded.repo_root ELSE sessions.repo_root END,
                title = CASE WHEN excluded.title != '' THEN excluded.title ELSE sessions.title END,
                summary = CASE WHEN excluded.summary != '' THEN excluded.summary ELSE sessions.summary END,
                user_goal = CASE WHEN excluded.user_goal != '' THEN excluded.user_goal ELSE sessions.user_goal END,
                key_outcomes = CASE WHEN excluded.key_outcomes != '' THEN excluded.key_outcomes ELSE sessions.key_outcomes END,
                files_touched_json = CASE WHEN excluded.files_touched_json != '[]' THEN excluded.files_touched_json ELSE sessions.files_touched_json END,
                transcript_path = CASE WHEN excluded.transcript_path != '' THEN excluded.transcript_path ELSE sessions.transcript_path END,
                step_count = MAX(sessions.step_count, excluded.step_count),
                last_indexed_step = MAX(sessions.last_indexed_step, excluded.last_indexed_step),
                parent_conversation_id = CASE WHEN excluded.parent_conversation_id != '' THEN excluded.parent_conversation_id ELSE sessions.parent_conversation_id END,
                nesting_depth = MAX(sessions.nesting_depth, excluded.nesting_depth),
                open_tasks = excluded.open_tasks,
                plan_json = excluded.plan_json,
                plan_at = excluded.plan_at,
                task_mtime_ns = excluded.task_mtime_ns,
                transcript_size = CASE WHEN excluded.transcript_size > 0 THEN excluded.transcript_size ELSE sessions.transcript_size END,
                transcript_mtime_ns = CASE WHEN excluded.transcript_mtime_ns > 0 THEN excluded.transcript_mtime_ns ELSE sessions.transcript_mtime_ns END,
                vector_synced = CASE WHEN excluded.summary != sessions.summary OR excluded.last_indexed_step > sessions.last_indexed_step THEN 0 ELSE sessions.vector_synced END,
                last_modified_at = MAX(sessions.last_modified_at, excluded.last_modified_at),
                created_at = CASE WHEN sessions.created_at != '' THEN sessions.created_at ELSE excluded.created_at END
            """,
            (
                conversation_id,
                source_app,
                norm_ws,
                repo_root,
                title,
                summary,
                user_goal,
                key_outcomes,
                files_json,
                transcript_path,
                step_count,
                last_indexed_step,
                parent_conversation_id,
                int(nesting_depth),
                open_tasks,
                json.dumps(plan, ensure_ascii=False) if plan is not None else "",
                plan_at,
                task_mtime_ns,
                int(transcript_size),
                int(transcript_mtime_ns),
                last_modified_at,
                created_at or last_modified_at or utc_now_iso(),
            ),
        )
        row = self.conn.execute(
            "SELECT * FROM sessions WHERE conversation_id = ?", (conversation_id,)
        ).fetchone()
        self.conn.execute(
            "DELETE FROM sessions_fts WHERE conversation_id = ?", (conversation_id,)
        )
        self.conn.execute(
            """
            INSERT INTO sessions_fts(
                conversation_id, workspace_path, title, user_goal, summary, key_outcomes, files_text
            ) VALUES(?, ?, ?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                row["workspace_path"],
                row["title"],
                row["user_goal"],
                row["summary"],
                row["key_outcomes"],
                files_text,
            ),
        )
        self.conn.commit()

    def get_session(self, conversation_id: str) -> Optional[dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM sessions WHERE conversation_id = ?", (conversation_id,)
        ).fetchone()
        return self._session_row_to_dict(row) if row else None

    def list_recent_sessions(
        self,
        *,
        workspace_path: str = "",
        exclude_conversation_id: str = "",
        limit: int = 5,
        include_subagents: bool = False,
    ) -> list[dict[str, Any]]:
        """List recent sessions scoped to the given workspace (or globally if empty)."""
        norm_ws = normalize_workspace_path(workspace_path)
        repo_root = find_git_root(norm_ws) if norm_ws else ""
        clauses = ["conversation_id != ?"]
        params: list[Any] = [exclude_conversation_id or ""]
        if not include_subagents:
            clauses.append("nesting_depth = 0 AND parent_conversation_id = ''")
        if norm_ws:
            ws_sql, ws_params = _workspace_sql_filter(norm_ws, repo_root)
            clauses.append(ws_sql)
            params.extend(ws_params)
        params.append(max(limit * 4, 100))
        rows = self.conn.execute(
            f"SELECT * FROM sessions WHERE {' AND '.join(clauses)} "
            "ORDER BY last_modified_at DESC LIMIT ?",
            params,
        ).fetchall()

        matched: list[tuple[int, int, str, dict[str, Any]]] = []
        for row in rows:
            item = self._session_row_to_dict(row)
            is_subagent = 1 if (item["nesting_depth"] > 0 or item["parent_conversation_id"]) else 0
            if is_subagent and not include_subagents:
                continue
            if norm_ws:
                rank = workspace_family_match(
                    item["workspace_path"], norm_ws, item["repo_root"], repo_root
                )
                if rank == 0:
                    continue
            else:
                rank = 1
            matched.append((1 - is_subagent, rank, item["last_modified_at"], item))

        matched.sort(key=lambda entry: (entry[0], entry[1], entry[2]), reverse=True)
        return [entry[3] for entry in matched[:limit]]

    def insert_turns(
        self,
        conversation_id: str,
        workspace_path: str,
        turns: list[dict[str, Any]],
    ) -> int:
        """Incrementally insert parsed user/assistant turns into turns and turns_fts."""
        if not turns:
            return 0
        norm_ws = normalize_workspace_path(workspace_path)
        repo_root = find_git_root(norm_ws) if norm_ws else ""
        inserted = 0
        for turn in turns:
            step_index = int(turn["step_index"])
            role = str(turn["role"])
            content = str(turn["content"]).strip()
            files = clean_file_list([str(f) for f in turn.get("files", []) if f], limit=25)
            created_at = str(turn.get("created_at", ""))
            if not content:
                continue
            cur = self.conn.execute(
                """
                INSERT OR IGNORE INTO turns(
                    conversation_id, step_index, role, workspace_path, repo_root, content, files_json, created_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    step_index,
                    role,
                    norm_ws,
                    repo_root,
                    content,
                    json.dumps(files),
                    created_at,
                ),
            )
            if cur.rowcount > 0:
                turn_id = cur.lastrowid
                self.conn.execute(
                    """
                    INSERT INTO turns_fts(
                        turn_id, conversation_id, workspace_path, role, content, files_text
                    ) VALUES(?, ?, ?, ?, ?, ?)
                    """,
                    (turn_id, conversation_id, norm_ws, role, content, " ".join(files)),
                )
                inserted += 1
        self.conn.commit()
        return inserted

    def count_session_turns(self, conversation_id: str) -> int:
        """Return total indexed turn count for a conversation."""
        row = self.conn.execute(
            "SELECT COUNT(*) AS c FROM turns WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        return int(row["c"]) if row else 0

    def get_session_turns(
        self, conversation_id: str, limit: int = 30, offset: int = 0
    ) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM turns WHERE conversation_id = ? ORDER BY step_index ASC LIMIT ? OFFSET ?",
            (conversation_id, limit, max(0, int(offset))),
        ).fetchall()
        return [
            {
                "step_index": int(r["step_index"]),
                "role": r["role"],
                "content": r["content"],
                "files": json.loads(r["files_json"] or "[]"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def search(
        self,
        query: str,
        *,
        workspace_path: str = "",
        scope: str = "all",
        category: str = "",
        exclude_conversation_id: str = "",
        limit: int = 10,
    ) -> dict[str, Any]:
        """Search distilled memories, session summaries, and indexed turns with BM25."""
        norm_ws = normalize_workspace_path(workspace_path)
        repo_root = find_git_root(norm_ws) if norm_ws else ""
        if scope == "workspace" and not norm_ws:
            return {"memories": [], "sessions": [], "turns": []}
        fts_and = build_fts_query(query, "AND")
        fts_or = build_fts_query(query, "OR")
        if not fts_or:
            return {
                "memories": self.list_memories(
                    workspace_path=norm_ws, scope=scope, category=category, limit=limit
                ),
                "sessions": [] if scope == "global" else self.list_recent_sessions(
                    workspace_path=norm_ws,
                    exclude_conversation_id=exclude_conversation_id,
                    limit=min(limit, 5),
                ),
                "turns": [],
            }

        memories = self._search_memories_fts(
            fts_and, fts_or, norm_ws, repo_root, scope, category, limit
        )
        sessions = self._search_sessions_fts(
            fts_and, fts_or, norm_ws, repo_root, scope, exclude_conversation_id, min(limit, 6)
        )
        turns = self._search_turns_fts(
            fts_and, fts_or, norm_ws, repo_root, scope, exclude_conversation_id, limit
        )
        return {"memories": memories, "sessions": sessions, "turns": turns}

    def _run_fts_with_fallback(self, sql: str, fts_and: str, fts_or: str, extra_params: tuple[Any, ...]) -> list[sqlite3.Row]:
        hits: list[sqlite3.Row] = []
        if fts_and:
            try:
                hits = self.conn.execute(sql, (1, fts_and, *extra_params)).fetchall()
            except sqlite3.OperationalError:
                hits = []
        if len(hits) < 3 and fts_or and fts_or != fts_and:
            try:
                or_hits = self.conn.execute(sql, (0, fts_or, *extra_params)).fetchall()
                seen_keys = {r[0] for r in hits}
                for row in or_hits:
                    key = row[0]
                    if key not in seen_keys:
                        seen_keys.add(key)
                        hits.append(row)
            except sqlite3.OperationalError:
                pass
        return hits

    def _add_term_coverage(self, items: list[dict[str, Any]], fts_and: str) -> None:
        """Record the share of query words each memory contains, using the FTS tokenizer.

        BM25 gives every word almost no weight when it appears in more than half of all
        memories, so coverage is what still separates a full match from a partial one.
        """
        terms = fts_and.split(" AND ") if fts_and else []
        if not items or not terms:
            return
        ids = [item["id"] for item in items]
        marks = ",".join("?" * len(ids))
        found = {mid: 0 for mid in ids}
        for term in terms:
            try:
                rows = self.conn.execute(
                    f"SELECT memory_id FROM memories_fts WHERE memories_fts MATCH ? AND memory_id IN ({marks})",
                    (term, *ids),
                ).fetchall()
            except sqlite3.OperationalError:
                continue
            for row in rows:
                found[row[0]] += 1
        for item in items:
            item["coverage"] = round(min(1.0, found[item["id"]] / len(terms)), 4)

    def _search_memories_fts(
        self,
        fts_and: str,
        fts_or: str,
        norm_ws: str,
        repo_root: str,
        scope: str,
        category: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        filters = ["m.status = 'active'", "m.feedback != 'incorrect'"]
        params = []
        if category:
            filters.append("m.category = ?")
            params.append(category)
        if scope in VALID_SCOPES:
            filters.append("m.scope = ?")
            params.append(scope)
        if norm_ws and scope != "global":
            ws_sql, ws_params = _workspace_sql_filter(norm_ws, repo_root, "m.")
            filters.append(f"(m.scope = 'global' OR {ws_sql})")
            params.extend(ws_params)
        sql = (
            "SELECT m.*, ? AS all_terms_matched, bm25(memories_fts) AS rank "
            "FROM memories_fts JOIN memories m ON m.id = memories_fts.memory_id "
            f"WHERE memories_fts MATCH ? AND {' AND '.join(filters)} "
            "ORDER BY rank LIMIT 60"
        )
        rows = self._run_fts_with_fallback(sql, fts_and, fts_or, tuple(params))
        ranked: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            item = self._memory_row_to_dict(row)
            if category and item["category"] != category:
                continue
            if scope == "global" and item["scope"] != "global":
                continue
            if scope == "workspace" and item["scope"] != "workspace":
                continue
            ws_boost = 0.0
            if item["scope"] == "workspace":
                match_str = workspace_family_match(
                    item["workspace_path"], norm_ws, item["repo_root"], repo_root
                )
                if norm_ws and match_str == 0:
                    continue
                ws_boost = float(match_str) * 2.0
            elif norm_ws:
                ws_boost = 0.5
            # Retrieval measures the match only. Standing preferences such as category,
            # source and recency are applied once, by hybrid_search, as tie-breakers.
            bm25 = max(0.0, -float(row["rank"]))
            score = bm25 + ws_boost + float(item["confidence"])
            item["all_terms_matched"] = bool(row["all_terms_matched"])
            # Unrounded: FTS5 floors the weight of a word found in most memories at 1e-6,
            # and the ratio between memories still carries its length normalization.
            item["bm25"] = bm25
            item["score"] = round(score, 3)
            ranked.append((score, item))

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        top = visible_memories(pair[1] for pair in ranked)[:limit]
        self._add_term_coverage(top, fts_and)
        if top:
            now = utc_now_iso()
            self.conn.executemany(
                "UPDATE memories SET access_count = access_count + 1, last_accessed_at = ? WHERE id = ?",
                [(now, m["id"]) for m in top],
            )
            self.conn.commit()
        return top

    def _search_sessions_fts(
        self,
        fts_and: str,
        fts_or: str,
        norm_ws: str,
        repo_root: str,
        scope: str,
        exclude_conversation_id: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        if scope == "global":
            return []
        ws_sql, params = _workspace_sql_filter(norm_ws, repo_root, "s.")
        sql = (
            "SELECT s.*, ? AS all_terms_matched, bm25(sessions_fts) AS rank "
            "FROM sessions_fts JOIN sessions s ON s.conversation_id = sessions_fts.conversation_id "
            f"WHERE sessions_fts MATCH ? AND s.conversation_id != ? AND {ws_sql} "
            "ORDER BY rank LIMIT 60"
        )
        rows = self._run_fts_with_fallback(sql, fts_and, fts_or, (exclude_conversation_id or "", *params))
        ranked: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            item = self._session_row_to_dict(row)
            ws_match = 1
            if norm_ws:
                ws_match = workspace_family_match(
                    item["workspace_path"], norm_ws, item["repo_root"], repo_root
                )
                if ws_match == 0:
                    continue
            is_subagent = item["nesting_depth"] > 0 or bool(item["parent_conversation_id"])
            sub_penalty = -0.6 if is_subagent else 0.0
            score = (
                (-float(row["rank"]))
                + float(ws_match) * 2.0
                + recency_boost(item["last_modified_at"])
                + sub_penalty
            )
            item["all_terms_matched"] = bool(row["all_terms_matched"])
            item["score"] = round(score, 3)
            ranked.append((score, item))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [pair[1] for pair in ranked[:limit]]

    def _search_turns_fts(
        self,
        fts_and: str,
        fts_or: str,
        norm_ws: str,
        repo_root: str,
        scope: str,
        exclude_conversation_id: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        if scope == "global":
            return []
        ws_sql, params = _workspace_sql_filter(norm_ws, repo_root, "t.")
        sql = (
            "SELECT t.*, s.title AS session_title, ? AS all_terms_matched, bm25(turns_fts) AS rank, "
            "snippet(turns_fts, 4, char(1), '', '…', 32) AS matched_text "
            "FROM turns_fts "
            "JOIN turns t ON t.id = turns_fts.turn_id "
            "LEFT JOIN sessions s ON s.conversation_id = t.conversation_id "
            f"WHERE turns_fts MATCH ? AND t.conversation_id != ? AND {ws_sql} "
            "ORDER BY rank LIMIT 80"
        )
        rows = self._run_fts_with_fallback(sql, fts_and, fts_or, (exclude_conversation_id or "", *params))
        ranked: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            ws_match = 1
            if norm_ws:
                ws_match = workspace_family_match(
                    row["workspace_path"], norm_ws, row["repo_root"], repo_root
                )
                if ws_match == 0:
                    continue
            score = (
                (-float(row["rank"]))
                + float(ws_match) * 2.0
                + recency_boost(row["created_at"])
            )
            ranked.append(
                (
                    score,
                    {
                        "conversation_id": row["conversation_id"],
                        "session_title": row["session_title"] or "",
                        "step_index": int(row["step_index"]),
                        "role": row["role"],
                        "workspace_path": row["workspace_path"],
                        "snippet": _matched_excerpt(row["content"], row["matched_text"]),
                        "files": json.loads(row["files_json"] or "[]"),
                        "created_at": row["created_at"],
                        "all_terms_matched": bool(row["all_terms_matched"]),
                        "score": round(score, 3),
                    },
                )
            )
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [pair[1] for pair in ranked[:limit]]

    def list_unsynced_memories(self, workspace_path: str = "", limit: int = 500) -> list[dict[str, Any]]:
        norm_ws = normalize_workspace_path(workspace_path)
        repo_root = find_git_root(norm_ws) if norm_ws else ""
        clauses = ["status = 'active'", "vector_synced = 0"]
        params: list[Any] = []
        if norm_ws:
            ws_sql, ws_params = _workspace_sql_filter(norm_ws, repo_root)
            clauses.append(f"(scope = 'global' OR {ws_sql})")
            params.extend(ws_params)
        params.append(limit)
        rows = self.conn.execute(
            f"SELECT * FROM memories WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC LIMIT ?",
            params,
        ).fetchall()
        return [self._memory_row_to_dict(r) for r in rows]

    def list_unsynced_sessions(self, workspace_path: str = "", limit: int = 300) -> list[dict[str, Any]]:
        norm_ws = normalize_workspace_path(workspace_path)
        repo_root = find_git_root(norm_ws) if norm_ws else ""
        clauses = ["vector_synced = 0", "summary != ''"]
        params: list[Any] = []
        if norm_ws:
            ws_sql, ws_params = _workspace_sql_filter(norm_ws, repo_root)
            clauses.append(ws_sql)
            params.extend(ws_params)
        params.append(limit)
        rows = self.conn.execute(
            f"SELECT * FROM sessions WHERE {' AND '.join(clauses)} ORDER BY last_modified_at DESC LIMIT ?",
            params,
        ).fetchall()
        return [self._session_row_to_dict(r) for r in rows]

    def list_unsynced_turns(self, workspace_path: str = "", limit: int = 1000) -> list[dict[str, Any]]:
        norm_ws = normalize_workspace_path(workspace_path)
        repo_root = find_git_root(norm_ws) if norm_ws else ""
        clauses = ["vector_synced = 0"]
        params: list[Any] = []
        if norm_ws:
            ws_sql, ws_params = _workspace_sql_filter(norm_ws, repo_root)
            clauses.append(ws_sql)
            params.extend(ws_params)
        params.append(limit)
        rows = self.conn.execute(
            f"SELECT * FROM turns WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?",
            params,
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "conversation_id": r["conversation_id"],
                "step_index": int(r["step_index"]),
                "role": r["role"],
                "workspace_path": r["workspace_path"],
                "repo_root": r["repo_root"],
                "content": r["content"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def mark_vectors_synced(
        self,
        *,
        memory_ids: Optional[list[str]] = None,
        session_ids: Optional[list[str]] = None,
        turn_pairs: Optional[list[tuple[str, int]]] = None,
    ) -> None:
        if memory_ids:
            self.conn.executemany(
                "UPDATE memories SET vector_synced = 1 WHERE id = ?",
                [(mid,) for mid in memory_ids],
            )
        if session_ids:
            self.conn.executemany(
                "UPDATE sessions SET vector_synced = 1 WHERE conversation_id = ?",
                [(cid,) for cid in session_ids],
            )
        if turn_pairs:
            self.conn.executemany(
                "UPDATE turns SET vector_synced = 1 WHERE conversation_id = ? AND step_index = ?",
                turn_pairs,
            )
        self.conn.commit()

    def reset_vector_sync_flags(self) -> None:
        self.conn.execute("UPDATE memories SET vector_synced = 0")
        self.conn.execute("UPDATE sessions SET vector_synced = 0")
        self.conn.execute("UPDATE turns SET vector_synced = 0")
        self.conn.commit()

    def prune(self, *, days_hook_state: int = 14, days_deleted_memories: int = 30) -> dict[str, int]:
        """Purge stale hook_state entries and old soft-deleted/superseded memories."""
        now = datetime.now(timezone.utc)
        hook_cutoff = (now - timedelta(days=days_hook_state)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        mem_cutoff = (now - timedelta(days=days_deleted_memories)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        c1 = self.conn.execute("DELETE FROM hook_state WHERE updated_at < ?", (hook_cutoff,)).rowcount
        c2 = self.conn.execute(
            "DELETE FROM memories WHERE (status = 'deleted' OR "
            "(status = 'superseded' AND category != 'decision')) AND updated_at < ?",
            (mem_cutoff,),
        ).rowcount
        self.conn.execute("PRAGMA optimize")
        self.conn.commit()
        return {"hook_state_pruned": int(c1 or 0), "memories_purged": int(c2 or 0)}

    def get_hook_state(self, conversation_id: str) -> dict[str, Any]:
        row = self.conn.execute(
            "SELECT * FROM hook_state WHERE conversation_id = ?", (conversation_id,)
        ).fetchone()
        if not row:
            return {
                "conversation_id": conversation_id,
                "session_started_at": "",
                "last_prompt_hash": "",
                "injected_ids": [],
            }
        return {
            "conversation_id": row["conversation_id"],
            "session_started_at": row["session_started_at"],
            "last_prompt_hash": row["last_prompt_hash"],
            "injected_ids": json.loads(row["injected_ids_json"] or "[]"),
        }

    def update_hook_state(
        self,
        conversation_id: str,
        *,
        session_started_at: Optional[str] = None,
        last_prompt_hash: Optional[str] = None,
        add_injected_ids: Optional[list[str]] = None,
        reset_injected: bool = False,
    ) -> None:
        current = self.get_hook_state(conversation_id)
        started = session_started_at if session_started_at is not None else current["session_started_at"]
        prompt_hash = last_prompt_hash if last_prompt_hash is not None else current["last_prompt_hash"]
        prior = [] if reset_injected else current["injected_ids"]
        ids = list(dict.fromkeys(prior + (add_injected_ids or [])))
        self.conn.execute(
            """
            INSERT INTO hook_state(
                conversation_id, session_started_at, last_prompt_hash, injected_ids_json, updated_at
            ) VALUES(?, ?, ?, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
                session_started_at = excluded.session_started_at,
                last_prompt_hash = excluded.last_prompt_hash,
                injected_ids_json = excluded.injected_ids_json,
                updated_at = excluded.updated_at
            """,
            (conversation_id, started, prompt_hash, json.dumps(ids), utc_now_iso()),
        )
        self.conn.commit()

    def stats(self, workspace_path: str = "") -> dict[str, Any]:
        norm_ws = normalize_workspace_path(workspace_path)
        total_mem = self.conn.execute(
            "SELECT COUNT(*) AS c FROM memories WHERE status = 'active'"
        ).fetchone()["c"]
        total_sess = self.conn.execute("SELECT COUNT(*) AS c FROM sessions").fetchone()["c"]
        total_turns = self.conn.execute("SELECT COUNT(*) AS c FROM turns").fetchone()["c"]
        sess_by_app = {
            str(r["source_app"]): int(r["c"])
            for r in self.conn.execute(
                "SELECT source_app, COUNT(*) AS c FROM sessions GROUP BY source_app"
            ).fetchall()
        }
        mem_by_app = {
            str(r["source_app"]): int(r["c"])
            for r in self.conn.execute(
                "SELECT source_app, COUNT(*) AS c FROM memories WHERE status = 'active' GROUP BY source_app"
            ).fetchall()
        }
        ws_mem = 0
        ws_sess = 0
        if norm_ws:
            ws_mem = len(self.list_memories(workspace_path=norm_ws, scope="workspace", limit=500))
            ws_sess = len(self.list_recent_sessions(workspace_path=norm_ws, limit=500))
        return {
            "db_path": str(self.db_path),
            "total_active_memories": int(total_mem),
            "total_sessions": int(total_sess),
            "total_turns": int(total_turns),
            "sessions_by_app": sess_by_app,
            "memories_by_app": mem_by_app,
            "workspace_path": norm_ws,
            "workspace_active_memories": ws_mem,
            "workspace_sessions": ws_sess,
            "last_import_at": self.get_meta("last_import_at"),
        }

    @staticmethod
    def _memory_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "scope": row["scope"],
            "workspace_path": row["workspace_path"],
            "repo_root": row["repo_root"],
            "category": row["category"],
            "content": row["content"],
            "source_conversation_id": row["source_conversation_id"],
            "source_type": row["source_type"],
            "source_app": row["source_app"] if "source_app" in row.keys() else "antigravity",
            "tags": json.loads(row["tags_json"] or "[]"),
            "confidence": float(row["confidence"]),
            "status": row["status"],
            "superseded_by": row["superseded_by"],
            "feedback": row["feedback"],
            "separate": bool(row["separate"]),
            "access_count": int(row["access_count"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _session_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "conversation_id": row["conversation_id"],
            "source_app": row["source_app"],
            "workspace_path": row["workspace_path"],
            "repo_root": row["repo_root"],
            "title": row["title"],
            "summary": row["summary"],
            "user_goal": row["user_goal"],
            "key_outcomes": row["key_outcomes"],
            "files_touched": json.loads(row["files_touched_json"] or "[]"),
            "transcript_path": row["transcript_path"],
            "step_count": int(row["step_count"]),
            "last_indexed_step": int(row["last_indexed_step"]),
            "parent_conversation_id": row["parent_conversation_id"] if "parent_conversation_id" in row.keys() else "",
            "nesting_depth": int(row["nesting_depth"]) if "nesting_depth" in row.keys() else 0,
            "open_tasks": row["open_tasks"] if "open_tasks" in row.keys() else "",
            "task_mtime_ns": int(row["task_mtime_ns"]),
            "transcript_size": int(row["transcript_size"]) if "transcript_size" in row.keys() else 0,
            "transcript_mtime_ns": int(row["transcript_mtime_ns"]) if "transcript_mtime_ns" in row.keys() else 0,
            "last_modified_at": row["last_modified_at"],
            "created_at": row["created_at"],
        }
