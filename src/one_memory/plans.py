"""Normalize explicit plan snapshots from coding assistants and task.md."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

STATES = ("pending", "in_progress", "completed")


def label(text: str) -> str:
    return " ".join(text.split())


def parse_plan(items: Any) -> list[dict[str, str]] | None:
    """An empty list clears a plan. Malformed input leaves the last good plan alone."""
    if not isinstance(items, list):
        return None
    tasks = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        text = item.get("step") or item.get("content") or item.get("subject")
        status = str(item.get("status", "")).strip().lower()
        if status in ("done", "cancelled", "canceled"):
            status = "completed"
        if status not in STATES or not isinstance(text, str) or not label(text):
            continue
        text = label(text)[:500]
        tasks[text.casefold()] = {"text": text, "status": status}
    return list(tasks.values()) if tasks or not items else None


def open_summary(plan: list[dict[str, str]]) -> str:
    return "; ".join([task["text"][:80] for task in plan if task["status"] != "completed"][:4])


def checklist(brain: Path | None) -> list[dict[str, str]] | None:
    if not brain:
        return None
    try:
        lines = (brain / "task.md").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    items = []
    fenced = False
    for line in lines:
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        if not fenced and (match := re.match(r"^\s*[-*+]\s+\[([ xX/])\]\s+(.+)$", line)):
            state = {" ": "pending", "/": "in_progress"}.get(match[1], "completed")
            items.append({"step": match[2], "status": state})
    return parse_plan(items)
