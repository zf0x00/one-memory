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


def priority(item: dict[str, Any]) -> dict[str, float]:
    """Standing order for listing memories without a query. Access counts are not votes."""
    category = item["category"]
    return {
        "explicit": .0012 if item["source_type"] == "explicit" else 0,
        "importance": {"decision": .0015, "preference": .001, "architecture": .0008,
                       "convention": .0006, "bugfix": .0005}.get(category, 0),
        "feedback": {"useful": .003, "irrelevant": -.006}.get(item.get("feedback"), 0),
    }


# Search relevance runs from 0 to 1. Standing preferences together add at most TIE_BAND,
# so they order memories that match about equally well and never one that matches
# clearly better. Shares are listed strongest first, and recency comes last.
# Measured window, from the same fixtures the value was chosen on: below 0.04 a 0.017
# similarity jitter beats an explicit decision in benchmarks/intelligence.py; above 0.07
# the decision bonus lifts a decision past a fact 0.014 more similar in the
# run_benchmark.py hybrid suite. 0.05 is near the middle of that narrow window.
TIE_BAND = 0.05
_SHARES = {"feedback": .46, "explicit": .22, "importance": .2, "project": .06, "freshness": .06}
_IMPORTANCE = {"decision": 1.0, "preference": .7, "architecture": .55, "convention": .4, "bugfix": .3}
_PATH = re.compile(r"[\w./-]+\.[a-zA-Z0-9]{1,8}\b")


def tie_breakers(item: dict[str, Any], *, in_project: bool, recency: float) -> dict[str, float]:
    """Bonuses in relevance units. recency is recency_boost(), from 0 to 0.35.

    Feedback marked irrelevant is a penalty and is not limited to the band.
    """
    feedback = item.get("feedback")
    shares = {
        "feedback": _SHARES["feedback"] if feedback == "useful" else -1.2 if feedback == "irrelevant" else 0,
        "explicit": _SHARES["explicit"] if item["source_type"] == "explicit" else 0,
        "importance": _SHARES["importance"] * _IMPORTANCE.get(item["category"], 0),
        "project": _SHARES["project"] if in_project else 0,
        "freshness": _SHARES["freshness"] * min(1.0, max(0.0, recency / .35)),
    }
    return {key: round(TIE_BAND * share, 6) for key, share in shares.items()}


def file_match(item: dict[str, Any], query: str) -> float:
    """Query-specific evidence: the request names a file this memory mentions."""
    paths = _PATH.findall(query)
    if paths and set(paths).intersection(_PATH.findall(item["content"])):
        return TIE_BAND
    return 0.0
