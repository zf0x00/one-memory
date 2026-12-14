"""Conservative, reversible filters for automatically inferred project facts."""

from __future__ import annotations

import re
from typing import Any, Iterable

_EXAMPLE = re.compile(
    r"^(?:[>|]|chat\s*#?\d+\b|(?:for example|e\.g\.|example(?: prompt)?|sample(?: prompt)?|"
    r"test (?:case|prompt)|hypothetical)\s*[:,—-]?\s+|[`“\"](?:remember|always|never)\b)"
    r"|\b(?:for (?:this|the) (?:test|demo|example|session) only|just for (?:now|today)|for this (?:chat|session|run|turn) only|only (?:in|for) this (?:chat|session|run|turn))\b",
    re.IGNORECASE,
)
_COMMAND = re.compile(r"^Project verification command observed: `([^`]+)`$")


def is_example(text: str) -> bool:
    return bool(_EXAMPLE.search(text.lstrip(" -*•\t")))


def canonical_command(cmd: str, workspace: str = "") -> str:
    """Normalize runner verbosity and paths only at complete argument boundaries."""
    cleaned = re.sub(r"\s+", " ", cmd.strip().rstrip("\"'`),;"))
    cleaned = re.sub(r"\s+-(?:q|v|s)(?=\s|$)", "", cleaned)
    if workspace and workspace != "/":
        cleaned = re.sub(r"(?<=\s)" + re.escape(workspace.rstrip("/")) + "/", "", cleaned)
    return re.sub(r"(?<=\s)\./(?=\S)", "", cleaned).strip()


def command_key(item: dict[str, Any]) -> tuple[str, str] | None:
    if item["source_type"] != "auto_stop":
        return None
    match = _COMMAND.fullmatch(item["content"])
    if not match:
        return None
    ws = item["workspace_path"]
    return ws, canonical_command(match[1], ws)


def visible_memories(items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Suppress old false positives and repeated commands without deleting source rows."""
    seen = set()
    result = []
    for item in items:
        if item.get("feedback") == "incorrect":
            continue
        if item["source_type"] == "auto_stop" and is_example(item["content"]):
            continue
        key = equivalent_key(item)
        if key:
            if key in seen:
                continue
            seen.add(key)
        result.append(item)
    return result


_TEST_RUNNER = re.compile(
    r"(?:(?:Use|use) ([a-z][a-z0-9-]*) for (?:running (?:project )?tests|testing)|"
    r"(?:Project tests|Tests) should run (?:using|with) ([a-z][a-z0-9-]*))[.!]?"
)


def equivalent_key(item: dict[str, Any]) -> tuple | None:
    """Group simple prose only. Keep paths, identifiers, flags and version strings literal."""
    if item.get("separate"):
        return None
    command = command_key(item)
    if command:
        return ("command", *command)
    text = item["content"].strip()
    runner = _TEST_RUNNER.fullmatch(text)
    if runner:
        return ("runner", item.get("scope"), item.get("workspace_path"), item.get("category"),
                runner[1] or runner[2])
    if not re.fullmatch(r"[A-Za-z]+(?: +[A-Za-z]+){2,}[.!]?", text):
        return None
    return (item.get("scope"), item.get("workspace_path"), item.get("category"),
            text.rstrip(".!"))


def priority(item: dict[str, Any], query: str = "") -> dict[str, float]:
    """Small bounded adjustments in reciprocal rank units. Access counts are not votes."""
    category = item["category"]
    adjustments = {
        "explicit": .0012 if item["source_type"] == "explicit" else 0,
        "importance": {"decision": .0015, "preference": .001, "architecture": .0008,
                       "convention": .0006, "bugfix": .0005}.get(category, 0),
        "feedback": {"useful": .003, "irrelevant": -.006}.get(item.get("feedback"), 0),
    }
    paths = re.findall(r"[\w./-]+\.[a-zA-Z0-9]{1,8}\b", query)
    if paths and set(paths).intersection(re.findall(r"[\w./-]+\.[a-zA-Z0-9]{1,8}\b", item["content"])):
        adjustments["file"] = .002
    return adjustments
