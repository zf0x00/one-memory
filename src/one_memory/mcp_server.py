"""Zero-dependency JSON-RPC 2.0 stdio MCP server for OneMemory (one-memory)."""

from __future__ import annotations

import fcntl
import json
import os
import socket
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, TextIO

from . import __version__
from .config import MemoryConfig, find_git_root, normalize_workspace_path
from .db import VALID_CATEGORIES, VALID_SCOPES, MemoryStore
from .handover import Project
from .intelligence import Review
from .plans import STATES
from .importer import import_all_surfaces
from .search import hybrid_search
from .vector_store import ZvecVectorStore

MCP_MAX_RESPONSE_CHARS = 7500
MCP_MAX_SEARCH_LIMIT = 15
MCP_MAX_LIST_LIMIT = 20
MCP_MAX_DETAIL_LIMIT = 25


def _truncate_text(value: Any, max_chars: int) -> str:
    text = str(value or "").strip()
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3].rstrip() + "..."


def _compact_memory(item: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": item.get("id", ""),
        "scope": item.get("scope", "workspace"),
        "category": item.get("category", "fact"),
        "source_app": item.get("source_app", "antigravity"),
        "content": _truncate_text(item.get("content", ""), 360),
        "workspace_path": item.get("workspace_path", ""),
        "updated_at": item.get("updated_at", ""),
    }
    if "rank_score" in item:
        out["rank_score"] = item["rank_score"]
    if item.get("tags"):
        out["tags"] = list(item["tags"])[:8]
    if item.get("source_conversation_id"):
        out["source_conversation_id"] = item["source_conversation_id"]
    if "rrf_score" in item:
        out["rrf_score"] = item["rrf_score"]
    if "vector_similarity" in item:
        out["vector_similarity"] = round(float(item["vector_similarity"]), 4)
    return out


def _compact_session(
    item: dict[str, Any], *, max_files: int = 8, max_summary: int = 300
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "conversation_id": item.get("conversation_id", ""),
        "source_app": item.get("source_app", "antigravity"),
        "title": _truncate_text(item.get("title", ""), 120),
        "workspace_path": item.get("workspace_path", ""),
        "summary": _truncate_text(item.get("summary") or item.get("user_goal", ""), max_summary),
        "files_touched": list(item.get("files_touched") or [])[:max_files],
        "step_count": int(item.get("step_count", 0)),
        "last_modified_at": item.get("last_modified_at", ""),
    }
    if item.get("open_tasks"):
        out["open_tasks"] = _truncate_text(item["open_tasks"], 180)
    if "rrf_score" in item:
        out["rrf_score"] = item["rrf_score"]
    if "vector_similarity" in item:
        out["vector_similarity"] = round(float(item["vector_similarity"]), 4)
    return out


def _compact_turn(item: dict[str, Any], *, max_content: int = 400) -> dict[str, Any]:
    text_key = "snippet" if "snippet" in item else "content"
    out: dict[str, Any] = {
        "step_index": int(item.get("step_index", 0)),
        "role": item.get("role", ""),
        text_key: _truncate_text(item.get(text_key, ""), max_content),
        "files": list(item.get("files") or [])[:5],
        "created_at": item.get("created_at", ""),
    }
    if item.get("conversation_id"):
        out["conversation_id"] = item["conversation_id"]
    if item.get("session_title"):
        out["session_title"] = _truncate_text(item["session_title"], 80)
    if "rrf_score" in item:
        out["rrf_score"] = item["rrf_score"]
    if "vector_similarity" in item:
        out["vector_similarity"] = round(float(item["vector_similarity"]), 4)
    return out


def _json_size(payload: Any) -> int:
    return len(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))


def _enforce_budget(
    payload: dict[str, Any],
    list_keys: tuple[str, ...],
    *,
    max_chars: int = MCP_MAX_RESPONSE_CHARS,
) -> dict[str, Any]:
    """Shrink variable-length result lists until compact JSON stays within budget."""
    while _json_size(payload) > max_chars:
        if "truncated" not in payload:
            payload["truncated"] = True
            payload["budget_note"] = (
                "Response trimmed to protect context budget; narrow query or page with offset."
            )
        longest_key = ""
        longest_len = 0
        for key in list_keys:
            val = payload.get(key)
            if isinstance(val, list) and len(val) > longest_len:
                longest_key = key
                longest_len = len(val)
        if not longest_key:
            break
        payload[longest_key].pop()
    return payload

def _review_tool(name: str, description: str, fields: dict, required: tuple = ()) -> dict:
    return {"name": "memory_" + name, "description": description, "inputSchema": {
        "type": "object", "required": list(required), "properties": {
            "workspace_path": {"type": "string"}, "scope": {"type": "string", "enum": ["workspace", "global"]},
            "offset": {"type": "integer", "minimum": 0}, "limit": {"type": "integer", "minimum": 1},
            **fields,
        }}}


_ID = {"memory_id": {"type": "string"}}
_REVIEW_TOOLS = [
    _review_tool("feedback", "Set or clear feedback on an active fact. Incorrect hides it from recall.",
                 {**_ID, "value": {"type": "string", "enum": ["useful", "irrelevant", "incorrect", "clear"]}},
                 ("memory_id", "value")),
    _review_tool("history", "Show observations and replacement history, including flagged facts.", _ID, ("memory_id",)),
    _review_tool("conflicts", "List possible conflicting settings and rules for review. Does not change facts.", {}),
    _review_tool("consolidate", "Preview automatic groups. Use separate or group with memory_id to override. "
                 "Preview with memory_id also suggests semantic neighbors for review.",
                 {**_ID, "action": {"type": "string", "enum": ["preview", "separate", "group"]}}),
    _review_tool("explain", "Replay a query and explain the current rank of one fact in the top 15.",
                 {**_ID, "query": {"type": "string"}}, ("memory_id", "query")),
    {"name": "memory_health", "description": "Check local database, server version and vector backlog. "
     "Optional vector verification checks every expected ID.",
     "inputSchema": {"type": "object", "properties": {"verify_vectors": {"type": "boolean"}}}},
]


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    *_REVIEW_TOOLS,
    {
        "name": "memory_handover",
        "description": "Resume a project with the last goal, outcome, files, open tasks and current decisions.",
        "inputSchema": {"type": "object", "properties": {
            "workspace_path": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 15},
        }},
    },
    {
        "name": "memory_decisions",
        "description": "Inspect project decision history, including replacements. Filter by any linked memory ID.",
        "inputSchema": {"type": "object", "properties": {
            "workspace_path": {"type": "string"}, "memory_id": {"type": "string"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 15},
            "offset": {"type": "integer", "minimum": 0},
        }},
    },
    {
        "name": "memory_task",
        "description": "List project tasks, or set a task status using its ID or exact text. List includes completed tasks.",
        "inputSchema": {"type": "object", "properties": {
            "workspace_path": {"type": "string"},
            "action": {"type": "string", "enum": ["list", "set"], "default": "list"},
            "task_id": {"type": "string"}, "text": {"type": "string", "maxLength": 500},
            "status": {"type": "string", "enum": list(STATES)},
            "limit": {"type": "integer", "minimum": 1, "maximum": 15},
            "offset": {"type": "integer", "minimum": 0},
        }},
    },
    {
        "name": "memory_search",
        "description": (
            "Search persistent workspace and global memory using hybrid semantic (zvec + local MTEB embeddings) "
            "and full-text BM25 (SQLite FTS5) retrieval. Use concise 2-6 keyword queries; outputs are compact and capped."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language query, topic, symbol, or file name."},
                "workspace_path": {
                    "type": "string",
                    "description": "Absolute workspace directory path. Defaults to current working directory.",
                },
                "scope": {
                    "type": "string",
                    "enum": ["all", "workspace", "global"],
                    "default": "all",
                },
                "category": {
                    "type": "string",
                    "enum": list(VALID_CATEGORIES),
                    "description": "Optional category filter.",
                },
                "limit": {"type": "integer", "default": 6, "minimum": 1, "maximum": 15},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_save",
        "description": (
            "Save a durable memory (user preference, architectural decision, bugfix root cause, project convention, "
            "or key fact) scoped to a workspace or globally across all projects."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Concise, self-contained statement to remember."},
                "category": {
                    "type": "string",
                    "enum": list(VALID_CATEGORIES),
                    "default": "fact",
                },
                "scope": {
                    "type": "string",
                    "enum": list(VALID_SCOPES),
                    "default": "workspace",
                },
                "workspace_path": {
                    "type": "string",
                    "description": "Workspace directory for workspace-scoped memories (defaults to cwd).",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional short tags for filtering/search.",
                },
                "replaces_id": {
                    "type": "string",
                    "description": "Optional prior memory ID superseded by this updated fact.",
                },
            },
            "required": ["content"],
        },
    },
    {
        "name": "memory_forget",
        "description": "Delete or invalidate an outdated or incorrect memory by its ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "description": "Memory ID (e.g. mem_abc123...)"},
                "reason": {"type": "string", "description": "Optional reason for forgetting."},
            },
            "required": ["memory_id"],
        },
    },
    {
        "name": "memory_list",
        "description": "List active memories and recent past chat summaries for a workspace (use first for broad recaps).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_path": {
                    "type": "string",
                    "description": "Workspace directory path (defaults to current working directory).",
                },
                "scope": {"type": "string", "enum": ["all", "workspace", "global"], "default": "all"},
                "category": {"type": "string", "enum": list(VALID_CATEGORIES)},
                "limit": {"type": "integer", "default": 8, "minimum": 1, "maximum": 20},
            },
        },
    },
    {
        "name": "memory_session_detail",
        "description": (
            "Inspect compact turn-by-turn history and touched files of a single past conversation by ID "
            "(paged with limit/offset, max 25 turns per call). Call only when memory_list/memory_search summaries lack needed detail."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "conversation_id": {"type": "string", "description": "Full conversation UUID."},
                "limit": {"type": "integer", "default": 10, "minimum": 1, "maximum": 25},
                "offset": {"type": "integer", "default": 0, "minimum": 0},
            },
            "required": ["conversation_id"],
        },
    },
    {
        "name": "memory_reindex",
        "description": "Import or refresh local Antigravity, Claude Code, and Codex conversations into the memory & zvec vector index.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_path": {
                    "type": "string",
                    "description": "Optional workspace path filter; omit to index all workspaces across harnesses.",
                },
                "surfaces": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["antigravity", "claude-code", "codex"]},
                    "description": "Optional list of harnesses to reindex (defaults to all).",
                },
                "sync_vectors": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "memory_prune",
        "description": "Prune expired hook_state records, purge old soft-deleted/superseded memories, and optimize SQLite.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "days_hook_state": {"type": "integer", "default": 14, "minimum": 1, "maximum": 365},
                "days_deleted_memories": {"type": "integer", "default": 30, "minimum": 1, "maximum": 365},
            },
        },
    },
]


class MemoryMCPServer:
    """Handles MCP JSON-RPC 2.0 tool requests over stdio."""

    def __init__(self, config: MemoryConfig) -> None:
        self.config = config
        self._vector_store = ZvecVectorStore(config)
        self._search_lock = threading.Lock()
        self._handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "memory_handover": self._tool_handover,
            "memory_decisions": self._tool_decisions,
            "memory_task": self._tool_task,
            "memory_search": self._tool_search,
            "memory_save": self._tool_save,
            "memory_forget": self._tool_forget,
            "memory_list": self._tool_list,
            "memory_session_detail": self._tool_session_detail,
            "memory_reindex": self._tool_reindex,
            "memory_prune": self._tool_prune,
        }

        for tool in _REVIEW_TOOLS:
            name = tool["name"]
            self._handlers[name] = lambda args, name=name: self._review(name, args)

    def _review(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "memory_health":
            from .doctor import diagnostics
            return diagnostics(self.config, verify_vectors=args.get("verify_vectors") is True)

        ws = self._default_ws(args)
        mid = str(args.get("memory_id", ""))
        scope = str(args.get("scope", "workspace"))
        with MemoryStore(self.config.db_path) as store:
            review = Review(store, ws, scope)
            if name == "memory_feedback":
                return review.feedback(mid, str(args.get("value", "")))
            if name == "memory_history":
                return self._page("observations", review.history(mid), args)
            if name == "memory_conflicts":
                return self._page("conflicts", review.conflicts(), args)
            if name == "memory_consolidate":
                action = str(args.get("action", "preview"))
                if mid:
                    item = review.get(mid)
                data = self._page("groups", review.groups(action, mid), args)
                data["action"] = action
                if mid and action == "preview" and self._vector_store.available():
                    with self._search_lock:
                        hits = self._vector_store.search(item["content"], workspace_path=ws if scope == "workspace" else "",
                            repo_root=review.repo if scope == "workspace" else "", scope=scope, doc_kind="memory",
                            category=item["category"], topk=10)
                    allowed = {i["id"] for i in review.active() if i["workspace_path"] == item["workspace_path"]}
                    data["review_only"] = [{"id": h["id"], "similarity": h["similarity"]} for h in hits
                                           if h["id"] != mid and h["id"] in allowed and h["similarity"] >= .85]
                return _enforce_budget(data, ("groups", "review_only"))
            item = review.get(mid)
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("query is required")
        with self._search_lock:
            hits = hybrid_search(self.config, query, workspace_path=ws, scope=scope, limit=15,
                                 vector_store=self._vector_store)
        data = {"id": mid, "feedback": item["feedback"], "status": item["status"],
                "source_app": item["source_app"], "source_type": item["source_type"],
                "vector_search_used": hits["vector_search_used"], "rank": None}
        for rank, hit in enumerate(hits["memories"], 1):
            if hit["id"] == mid:
                data.update(rank=rank, factors=hit["ranking"], score=hit["rank_score"],
                            keyword_score=hit.get("score"), coverage=hit.get("coverage"),
                            similarity=hit.get("vector_similarity"))
                break
        return data

    def _default_ws(self, args: dict[str, Any]) -> str:
        raw = args.get("workspace_path")
        if raw:
            return normalize_workspace_path(str(raw))
        env_ws = (
            os.environ.get("ONE_MEMORY_WORKSPACE_PATH")
            or os.environ.get("ANTIGRAVITY_WORKSPACE_PATH")
            or os.environ.get("CLAUDE_PROJECT_DIR")
            or os.getcwd()
        )
        return normalize_workspace_path(env_ws)

    def _current_conv_id(self) -> str:
        return (
            os.environ.get("ANTIGRAVITY_CONVERSATION_ID")
            or os.environ.get("CLAUDE_SESSION_ID")
            or os.environ.get("CODEX_THREAD_ID")
            or ""
        )

    def _tool_handover(self, args: dict[str, Any]) -> dict[str, Any]:
        limit = max(1, min(15, int(args.get("limit", 5))))
        with MemoryStore(self.config.db_path) as store:
            data = Project(store, self._default_ws(args)).handover(
                exclude=self._current_conv_id(), limit=limit,
            )
        for decision in data["decisions"]:
            decision["content"] = _truncate_text(decision["content"], 360)
        return _enforce_budget(data, ("recent_sessions", "open_tasks", "decisions"))

    @staticmethod
    def _page(key: str, items: list[dict[str, Any]], args: dict[str, Any]) -> dict[str, Any]:
        offset = max(0, int(args.get("offset", 0)))
        limit = max(1, min(15, int(args.get("limit", 8))))
        data = {key: items[offset:offset + limit], "total": len(items), "offset": offset}
        _enforce_budget(data, (key,), max_chars=MCP_MAX_RESPONSE_CHARS - 50)
        data["has_more"] = offset + len(data[key]) < len(items)
        return data

    def _tool_decisions(self, args: dict[str, Any]) -> dict[str, Any]:
        with MemoryStore(self.config.db_path) as store:
            items = Project(store, self._default_ws(args)).decisions(
                history=True, memory_id=str(args.get("memory_id", "")),
            )
        for item in items:
            item["content"] = _truncate_text(item["content"], 1000)
        return self._page("decisions", items, args)

    def _tool_task(self, args: dict[str, Any]) -> dict[str, Any]:
        with MemoryStore(self.config.db_path) as store:
            project = Project(store, self._default_ws(args))
            action = args.get("action", "list")
            if action == "list":
                return self._page("tasks", project.tasks(), args)
            if action != "set":
                raise ValueError("Expected list or set")
            return project.update_task(
                status=args.get("status", ""), text=args.get("text", ""), task_id=args.get("task_id", ""),
                source_app=self.config.harness, conversation_id=self._current_conv_id(),
            )

    def _tool_search(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("query is required")
        ws = self._default_ws(args)
        scope = str(args.get("scope", "all"))
        category = str(args.get("category", ""))
        limit = max(1, min(MCP_MAX_SEARCH_LIMIT, int(args.get("limit", 6))))
        exclude_id = self._current_conv_id()
        with self._search_lock:
            raw = hybrid_search(
                self.config,
                query,
                workspace_path=ws,
                scope=scope,
                category=category,
                exclude_conversation_id=exclude_id,
                limit=limit,
                use_vectors=True,
                vector_store=self._vector_store,
            )
        payload: dict[str, Any] = {
            "query": raw["query"],
            "workspace_path": raw["workspace_path"],
            "vector_search_used": raw["vector_search_used"],
            "memories": [_compact_memory(m) for m in raw.get("memories", [])],
            "sessions": [_compact_session(s) for s in raw.get("sessions", [])],
            "turns": [_compact_turn(t, max_content=300) for t in raw.get("turns", [])[: max(3, min(limit, 8))]],
        }
        return _enforce_budget(payload, ("turns", "sessions", "memories"))

    def recall_for_hook(self, req: dict[str, Any]) -> dict[str, Any]:
        """Serve warm hybrid search over the local UNIX domain socket for PreInvocation."""
        query = str(req.get("query", "")).strip()
        if not query:
            return {"server_version": __version__, "memories": [], "turns": [], "vector_search_used": False}
        ws = normalize_workspace_path(str(req.get("workspace_path", "")))
        exclude_id = str(req.get("exclude_conversation_id", ""))
        limit = max(1, min(10, int(req.get("limit", 5))))
        with self._search_lock:
            return hybrid_search(
                self.config,
                query,
                workspace_path=ws,
                scope="workspace" if ws else "global",
                exclude_conversation_id=exclude_id,
                limit=limit,
                use_vectors=True,
                vector_store=self._vector_store,
                # The hook's relevance gate cannot admit memories found by meaning alone.
                memory_pass=False,
            )

    def _tool_save(self, args: dict[str, Any]) -> dict[str, Any]:
        content = str(args.get("content", "")).strip()
        if not content:
            raise ValueError("content is required")
        scope = str(args.get("scope", "workspace"))
        ws = "" if scope == "global" else self._default_ws(args)
        category = str(args.get("category", "fact"))
        tags = args.get("tags") or []
        replaces_id = str(args.get("replaces_id", ""))
        conv_id = self._current_conv_id()

        with MemoryStore(self.config.db_path) as store:
            saved = store.save_memory(
                content,
                category=category,
                scope=scope,
                workspace_path=ws,
                source_conversation_id=conv_id,
                source_type="explicit",
                source_app=self.config.harness,
                tags=[str(t) for t in tags],
                confidence=1.0,
                replaces_id=replaces_id,
            )

        vector_synced = False
        vstore = self._vector_store
        if vstore.available():
            try:
                with self._search_lock:
                    if replaces_id and replaces_id != saved["id"]:
                        vstore.delete_ids([replaces_id])
                    repo_root = find_git_root(saved["workspace_path"]) if saved["workspace_path"] else ""
                    written = vstore.upsert_items(
                        [
                            {
                                "id": saved["id"],
                                "text": saved["content"],
                                "doc_kind": "memory",
                                "scope": saved["scope"],
                                "workspace_path": saved["workspace_path"],
                                "repo_root": repo_root,
                                "category": saved["category"],
                                "source_id": saved["id"],
                            }
                        ]
                    )
                if written == 1:
                    with MemoryStore(self.config.db_path) as store:
                        store.mark_vectors_synced(memory_ids=[saved["id"]])
                    vector_synced = True
            except Exception:
                vector_synced = False

        saved["vector_synced"] = vector_synced
        return saved

    def _tool_forget(self, args: dict[str, Any]) -> dict[str, Any]:
        memory_id = str(args.get("memory_id", "")).strip()
        if not memory_id:
            raise ValueError("memory_id is required")
        reason = str(args.get("reason", ""))
        with MemoryStore(self.config.db_path) as store:
            res = store.forget_memory(memory_id, reason=reason)
        vstore = self._vector_store
        if vstore.available():
            try:
                with self._search_lock:
                    vstore.delete_ids([memory_id])
            except Exception:
                pass
        return res

    def _tool_list(self, args: dict[str, Any]) -> dict[str, Any]:
        ws = self._default_ws(args)
        scope = str(args.get("scope", "all"))
        category = str(args.get("category", ""))
        limit = max(1, min(MCP_MAX_LIST_LIMIT, int(args.get("limit", 8))))
        exclude_id = self._current_conv_id()
        with MemoryStore(self.config.db_path) as store:
            memories = store.list_memories(
                workspace_path=ws, scope=scope, category=category, limit=limit
            )
            sessions = [] if scope == "global" else store.list_recent_sessions(
                workspace_path=ws,
                exclude_conversation_id=exclude_id,
                limit=min(limit, 8),
            )
            stats = store.stats(ws)
        payload: dict[str, Any] = {
            "workspace_path": ws,
            "stats": stats,
            "memories": [_compact_memory(m) for m in memories],
            "recent_sessions": [_compact_session(s) for s in sessions],
        }
        return _enforce_budget(payload, ("recent_sessions", "memories"))

    def _tool_session_detail(self, args: dict[str, Any]) -> dict[str, Any]:
        conv_id = str(args.get("conversation_id", "")).strip()
        if not conv_id:
            raise ValueError("conversation_id is required")
        limit = max(1, min(MCP_MAX_DETAIL_LIMIT, int(args.get("limit", 10))))
        offset = max(0, int(args.get("offset", 0)))
        with MemoryStore(self.config.db_path) as store:
            session = store.get_session(conv_id)
            total_turns = store.count_session_turns(conv_id)
            turns = store.get_session_turns(conv_id, limit=limit, offset=offset)
        if not session and not turns:
            return {"found": False, "conversation_id": conv_id}
        payload: dict[str, Any] = {
            "found": True,
            "session": _compact_session(session, max_files=16, max_summary=400) if session else None,
            "total_turns": total_turns,
            "offset": offset,
            "returned_turns": 0,
            "has_more": False,
            "turns": [_compact_turn(t, max_content=400) for t in turns],
        }
        payload["returned_turns"] = len(payload["turns"])
        payload["has_more"] = (offset + payload["returned_turns"]) < total_turns
        _enforce_budget(payload, ("turns",), max_chars=MCP_MAX_RESPONSE_CHARS - 8)
        payload["returned_turns"] = len(payload["turns"])
        payload["has_more"] = (offset + payload["returned_turns"]) < total_turns
        return payload

    def _tool_reindex(self, args: dict[str, Any]) -> dict[str, Any]:
        ws = str(args.get("workspace_path", "")).strip()
        sync_vectors = bool(args.get("sync_vectors", True))
        raw_surfaces = args.get("surfaces")
        surfaces = (
            {str(s) for s in raw_surfaces if s}
            if isinstance(raw_surfaces, list) and raw_surfaces
            else None
        )
        with self._search_lock:
            report = import_all_surfaces(
                self.config,
                workspace_filter=ws,
                sync_vectors=sync_vectors,
                surfaces=surfaces,
            )
        report["vector_status"] = self._vector_store.status()
        return report

    def _tool_prune(self, args: dict[str, Any]) -> dict[str, Any]:
        days_hook = max(1, int(args.get("days_hook_state", 14)))
        days_mem = max(1, int(args.get("days_deleted_memories", 30)))
        with MemoryStore(self.config.db_path) as store:
            res = store.prune(days_hook_state=days_hook, days_deleted_memories=days_mem)
            res["stats"] = store.stats()
        return res

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request object and return response (or None for notifications)."""
        req_id = request.get("id")
        method = str(request.get("method", ""))
        params = request.get("params") or {}

        if req_id is None:
            return None

        if method == "initialize":
            proto = str(params.get("protocolVersion") or "2024-11-05")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "one-memory", "version": __version__},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOL_DEFINITIONS},
            }

        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": []}}

        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": []}}

        if method == "tools/call":
            name = str(params.get("name", ""))
            args = params.get("arguments") or {}
            handler = self._handlers.get(name)
            if not handler:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
                        "isError": True,
                    },
                }
            try:
                output = handler(args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps(output, separators=(",", ":"), ensure_ascii=False)}
                        ],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


class RecallSocketServer:
    """Lightweight local AF_UNIX bridge allowing hooks to query warm ONNX + zvec memory."""

    def __init__(self, mcp_server: MemoryMCPServer, socket_path: Path) -> None:
        self.mcp_server = mcp_server
        self.socket_path = Path(socket_path)
        self.lock_path = Path(str(self.socket_path) + ".lock")
        self._lock_file: Any = None
        self._inode: int | None = None
        self._monitor: threading.Thread | None = None
        self._sock: socket.socket | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def supervise(self, interval: float = 2.0) -> None:
        """Let surviving stdio clients take over after a server exits or loses its listener."""
        from .hooks import _query_warm_recall_socket

        self.start()

        def monitor():
            from .doctor import background_audit
            raw = os.environ.get("ONE_MEMORY_AUDIT_SECONDS", "0")
            period = max(60, int(raw)) if raw.isdigit() and 0 < len(raw) < 10 and int(raw) else 0
            due = time.monotonic() + period
            audit = None
            delay = interval
            misses = 0
            while not self._stop_event.wait(delay):
                if self._sock is not None:
                    if self._owns_path() and self._thread and self._thread.is_alive():
                        if _query_warm_recall_socket(self.mcp_server.config, query="", workspace_path="",
                                                    exclude_conversation_id="") is not None:
                            misses = 0
                            if period and time.monotonic() >= due and (not audit or not audit.is_alive()):
                                due = time.monotonic() + period
                                cfg = self.mcp_server.config
                                if cfg.enable_vectors and cfg.db_path.is_file():
                                    audit = threading.Thread(target=background_audit, args=(cfg,), daemon=True)
                                    audit.start()
                            continue
                        misses += 1
                        if misses < 3:
                            continue
                    self._disconnect()
                if self.start():
                    delay, misses = interval, 0
                else:
                    delay = min(10.0, delay * 2)

        self._monitor = threading.Thread(target=monitor, daemon=True)
        self._monitor.start()

    def _owns_path(self) -> bool:
        try:
            return self._inode is not None and self.socket_path.lstat().st_ino == self._inode
        except OSError:
            return False

    def start(self) -> bool:
        if self._sock is not None or self._stop_event.is_set():
            return False
        try:
            self.socket_path.parent.mkdir(parents=True, exist_ok=True)
            lock_handle = open(self.lock_path, "a+", encoding="utf-8")
            try:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                # Another active MCP process already owns the warm recall socket.
                lock_handle.close()
                return False

            self._lock_file = lock_handle
            if self.socket_path.exists() or self.socket_path.is_symlink():
                if self.socket_path.is_symlink() or not self.socket_path.is_socket():
                    self._release_lock()
                    return False
                # A live older listener may not use the lock. Only unlink a refused socket.
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                    probe.settimeout(.1)
                    try:
                        probe.connect(str(self.socket_path))
                    except ConnectionRefusedError:
                        self.socket_path.unlink()
                    else:
                        self._release_lock()
                        return False
            sock = self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.bind(str(self.socket_path))
            self._inode = self.socket_path.lstat().st_ino
            os.chmod(self.socket_path, 0o600)
            sock.listen(8)
            sock.settimeout(0.5)
            self._thread = threading.Thread(target=self._serve_loop, args=(sock,), daemon=True)
            self._thread.start()
            return True
        except OSError:
            self._disconnect()
            return False

    def _release_lock(self) -> None:
        if self._lock_file is not None:
            try:
                fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                self._lock_file.close()
            except OSError:
                pass
            self._lock_file = None

    def _serve_loop(self, listener: socket.socket) -> None:
        while listener is self._sock and not self._stop_event.is_set():
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                with conn:
                    conn.settimeout(2.0)
                    raw = b""
                    while not raw.endswith(b"\n") and len(raw) < 65536:
                        chunk = conn.recv(4096)
                        if not chunk:
                            break
                        raw += chunk
                    if not raw.strip():
                        continue
                    req = json.loads(raw.decode("utf-8", errors="replace"))
                    resp = self.mcp_server.recall_for_hook(req if isinstance(req, dict) else {})
                    conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
            except Exception:
                pass

    def close(self) -> None:
        self._stop_event.set()
        if self._monitor:
            self._monitor.join()
        self._disconnect()

    def _disconnect(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._owns_path():
            try:
                self.socket_path.unlink()
            except OSError:
                pass
        self._inode = None
        self._release_lock()


def serve_stdio(
    config: MemoryConfig,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    *,
    enable_recall_socket: bool = True,
) -> None:
    """Run the newline-delimited JSON-RPC 2.0 MCP server loop over stdio."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    server = MemoryMCPServer(config)
    recall_sock = (
        RecallSocketServer(server, config.recall_socket_path)
        if enable_recall_socket
        else None
    )
    if recall_sock:
        recall_sock.supervise()

    try:
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_stream.write(json.dumps(err) + "\n")
                out_stream.flush()
                continue

            if not isinstance(req, dict):
                continue

            try:
                resp = server.handle_request(req)
            except Exception:
                req_id = req.get("id")
                if req_id is None:
                    continue
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32603, "message": traceback.format_exc(limit=2)},
                }

            if resp is not None:
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()
    finally:
        if recall_sock:
            recall_sock.close()
