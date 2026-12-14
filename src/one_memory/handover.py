"""Project-level handovers, evidence-backed tasks and decision history."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from .config import find_git_root, normalize_workspace_path, workspace_family_match
from .db import MemoryStore, _workspace_sql_filter
from .plans import STATES, label
from .quality import visible_memories


def _time(value: str) -> float:
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()
    except (ValueError, OverflowError, OSError):
        return 0.0


def _clip(value: str, length: int) -> str:
    text = label(value)
    return text if len(text) <= length else text[:length - 1] + "…"


class Project:
    def __init__(self, store: MemoryStore, workspace: str):
        self.store = store
        self.ws = normalize_workspace_path(workspace)
        if not self.ws:
            raise ValueError("Project handovers require a workspace")
        self.repo = find_git_root(self.ws)
        self.key = self.repo or self.ws

    def _task_id(self, text: str) -> str:
        key = self.key + "\0" + label(text).casefold()
        return "task_" + hashlib.sha256(key.encode()).hexdigest()[:16]

    def tasks(self, exclude: str = "") -> list[dict[str, Any]]:
        """Reconcile the latest plan per chat by label, using the plan's own timestamp."""
        ws_sql, params = _workspace_sql_filter(self.ws, self.repo)
        rows = self.store.conn.execute(
            "SELECT conversation_id, source_app, last_modified_at, workspace_path, repo_root, "
            "open_tasks, plan_json, plan_at FROM sessions "
            "WHERE nesting_depth=0 AND parent_conversation_id='' AND conversation_id != ? "
            "AND (open_tasks != '' OR plan_json != '') AND " + ws_sql, (exclude, *params),
        )
        current = {}

        def consider(item: dict[str, Any]) -> None:
            # A completion wins ties between plan events, regardless of import order.
            rank = (_time(item["updated_at"]), item["manual"], item["status"] == "completed",
                    item["conversation_id"])
            old = current.get(item["id"])
            if not old or rank > old[0]:
                current[item["id"]] = (rank, item)

        for row in rows:
            if not workspace_family_match(row["workspace_path"], self.ws, row["repo_root"], self.repo):
                continue
            if row["plan_json"]:
                plan = json.loads(row["plan_json"])
            else:
                # v0.3 stored a short semicolon-separated display string.
                plan = [{"text": label(t), "status": "pending"} for t in row["open_tasks"].split("; ") if label(t)]
            for entry in plan:
                consider({
                    "id": self._task_id(entry["text"]), **entry, "source_app": row["source_app"],
                    "conversation_id": row["conversation_id"], "manual": False,
                    "updated_at": row["plan_at"] or row["last_modified_at"],
                })
        for row in self.store.conn.execute(
            "SELECT id, text, status, source_app, conversation_id, updated_at FROM task_updates WHERE project=?",
            (self.key,),
        ):
            consider({**dict(row), "manual": True})
        return [item for _, item in sorted(
            current.values(), key=lambda pair: (STATES.index(pair[1]["status"]), -pair[0][0], pair[1]["id"])
        )]

    def update_task(self, *, status: str, text: str = "", task_id: str = "",
                    source_app: str, conversation_id: str = "") -> dict[str, Any]:
        text = label(text)
        if status not in STATES or bool(text) == bool(task_id) or len(text) > 500:
            raise ValueError("Provide one task ID or 1–500 characters of task text and a valid status")
        if task_id:
            known = next((t for t in self.tasks() if t["id"] == task_id), None)
            if not known:
                raise ValueError("Unknown task in this project")
            text = known["text"]
        item = {
            "id": self._task_id(text), "text": text, "status": status,
            "source_app": source_app, "conversation_id": conversation_id,
            "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        with self.store.conn:
            self.store.conn.execute(
                "INSERT INTO task_updates(id, project, text, status, source_app, conversation_id, updated_at) "
                "VALUES(:id, :project, :text, :status, :source_app, :conversation_id, :updated_at) "
                "ON CONFLICT(id) DO UPDATE SET status=excluded.status, updated_at=excluded.updated_at, "
                "source_app=excluded.source_app, conversation_id=excluded.conversation_id, text=excluded.text",
                {**item, "project": self.key},
            )
        return {**item, "manual": True}

    def decisions(self, *, history: bool = False, memory_id: str = "") -> list[dict[str, Any]]:
        ws_sql, params = _workspace_sql_filter(self.ws, self.repo)
        statuses = "('active','superseded')" if history else "('active')"
        rows = self.store.conn.execute(
            "SELECT * FROM memories WHERE scope='workspace' AND category='decision' "
            f"AND status IN {statuses} AND {ws_sql} ORDER BY created_at DESC, rowid DESC", params,
        )
        items = visible_memories(
            self.store._memory_row_to_dict(r) for r in rows
            if workspace_family_match(r["workspace_path"], self.ws, r["repo_root"], self.repo)
        )
        ids = {m["id"] for m in items}
        if memory_id:
            if memory_id not in ids:
                return []
            # Follow both directions, including a merge into a pre-existing fact.
            links = {}
            for m in items:
                if m["superseded_by"] in ids:
                    links.setdefault(m["id"], set()).add(m["superseded_by"])
                    links.setdefault(m["superseded_by"], set()).add(m["id"])
            family, todo = set(), [memory_id]
            while todo:
                mid = todo.pop()
                family.add(mid)
                todo.extend(links.get(mid, set()) - family)
            items = [m for m in items if m["id"] in family]
        result = []
        for m in items:
            item = {k: m[k] for k in ("id", "content", "status", "source_type", "source_app",
                                      "source_conversation_id", "created_at", "updated_at")}
            if m["superseded_by"] in ids:
                item["superseded_by"] = m["superseded_by"]
            result.append(item)
        return result

    def handover(self, *, exclude: str = "", limit: int = 5,
                 sessions: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if sessions is None:
            sessions = self.store.list_recent_sessions(
                workspace_path=self.ws, exclude_conversation_id=exclude, limit=limit,
            )
        recent = []
        for s in sessions:
            goal = s.get("user_goal", "")
            recent.append({
                "conversation_id": s["conversation_id"], "source_app": s.get("source_app", ""),
                "last_modified_at": s.get("last_modified_at", ""), "title": _clip(s.get("title", ""), 120),
                "goal": _clip(goal.rsplit(" | Latest: ", 1)[-1], 160),
                "outcome": _clip(s.get("key_outcomes", ""), 240),
                "files": [_clip(f, 100) for f in s.get("files_touched", [])[:5]],
            })
        tasks = [t for t in self.tasks(exclude) if t["status"] != "completed"]
        tasks.sort(key=lambda t: t["status"] != "in_progress")
        decisions = self.decisions()
        return {
            "workspace_path": self.ws, "latest": recent[0] if recent else None,
            "open_tasks": tasks[:limit], "open_task_count": len(tasks),
            "decisions": decisions[:limit], "decision_count": len(decisions),
            "recent_sessions": recent[1:limit],
        }
