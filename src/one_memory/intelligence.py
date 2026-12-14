"""Project-scoped review of memory evidence, grouping and corrections."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from .config import find_git_root, normalize_workspace_path, workspace_family_match
from .db import MemoryStore, _workspace_sql_filter
from .quality import equivalent_key, visible_memories

# Deliberately narrow. Differences are review candidates, never automatic replacements.
_SETTING = re.compile(r"^(?:the )?([\w .-]{2,80}?)\s*(?:=|:| is | should be | must be )\s*([^\n]{1,100})$", re.I)
_USE = re.compile(r"^(?:we (?:decided to )?|always )?use (\S+) (?:for|as) (.{2,80})$", re.I)
_RULE = re.compile(r"^(always|never|do not) (.{2,100})$", re.I)


def claim(text: str) -> tuple[str, str] | None:
    text = " ".join(text.split()).rstrip(".!")
    text = re.sub(r"^correction:\s+", "", text, flags=re.I)
    if m := _RULE.fullmatch(text):
        return "rule " + m[2].casefold(), "allow" if m[1].lower() == "always" else "deny"
    if m := _USE.fullmatch(text):
        return m[2].casefold(), m[1]
    if m := _SETTING.fullmatch(text):
        return m[1].strip().casefold(), m[2].strip()
    return None


class Review:
    def __init__(self, store: MemoryStore, workspace: str, scope: str = "workspace"):
        self.db = store.conn
        self.ws = normalize_workspace_path(workspace)
        self.repo = find_git_root(self.ws) if self.ws else ""
        if scope not in ("workspace", "global") or (scope == "workspace" and not self.ws):
            raise ValueError("Choose one project or global scope")
        clause, params = _workspace_sql_filter(self.ws, self.repo) if scope == "workspace" else ("1=1", [])
        rows = self.db.execute(
            f"SELECT * FROM memories WHERE scope=? AND status!='deleted' AND {clause} ORDER BY created_at, rowid",
            (scope, *params),
        )
        self.items = {r["id"]: store._memory_row_to_dict(r) for r in rows if scope == "global" or
                      workspace_family_match(r["workspace_path"], self.ws, r["repo_root"], self.repo)}

    def get(self, mid: str) -> dict[str, Any]:
        if mid not in self.items:
            raise ValueError("Unknown memory in this scope")
        return self.items[mid]

    def active(self):
        for item in self.items.values():
            if item["status"] == "active" and visible_memories([item]):
                yield item

    def feedback(self, mid: str, value: str) -> dict:
        self.get(mid)
        if value not in ("useful", "irrelevant", "incorrect", "clear"):
            raise ValueError("Choose useful, irrelevant, incorrect or clear")
        with self.db:
            if not self.db.execute("UPDATE memories SET feedback=? WHERE id=? AND status='active'",
                                   ("" if value == "clear" else value, mid)).rowcount:
                raise ValueError("Feedback requires an active memory")
        return {"id": mid, "feedback": value}

    def conflicts(self) -> list[dict]:
        groups = defaultdict(dict)
        for item in self.active():
            pair = claim(item["content"])
            if pair:
                groups[(item["workspace_path"], pair[0])].setdefault(pair[1], item["id"])
        return [{"subject": key, "values": [{"value": v, "id": mid} for v, mid in list(values.items())[:10]],
                 "distinct_values": len(values)}
                for (_, key), values in groups.items() if len(values) > 1]

    def groups(self, action: str, mid: str) -> list[dict]:
        if action not in ("preview", "separate", "group"):
            raise ValueError("Use preview, separate or group")
        if action != "preview":
            item = self.get(mid)
            if item["status"] != "active" or not equivalent_key({**item, "separate": False}):
                raise ValueError("Choose an active groupable memory")
            with self.db:
                self.db.execute("UPDATE memories SET separate=? WHERE id=?", (action == "separate", mid))
            item["separate"] = action == "separate"
        groups = defaultdict(list)
        for item in self.active():
            key = equivalent_key(item)
            if key:
                groups[key].append(item)
        return [{"example": group[0]["content"][:200], "ids": [i["id"] for i in group[:30]],
                 "count": len(group)} for group in groups.values() if len(group) > 1]

    def history(self, mid: str) -> list[dict]:
        self.get(mid)
        links = defaultdict(set)
        for i, item in self.items.items():
            target = item["superseded_by"]
            if target in self.items:
                links[i].add(target)
                links[target].add(i)
        family, todo = set(), [mid]
        while todo:
            current = todo.pop()
            family.add(current)
            todo.extend(links[current] - family)
        result = []
        for i, item in self.items.items():
            if i not in family:
                continue
            sources = self.db.execute(
                "SELECT app, conversation, source, observed_at FROM observations WHERE memory_id=? "
                "ORDER BY observed_at, app, conversation", (i,))
            for source in sources:
                result.append({"id": i, "content": item["content"][:360], "status": item["status"],
                               "feedback": item["feedback"], "superseded_by": item["superseded_by"]
                               if item["superseded_by"] in family else "", **dict(source)})
        return result
