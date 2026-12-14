"""Deterministic offline and optional LLM extractor for OneMemory session memories."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

from .plans import checklist, open_summary
from .quality import canonical_command, is_example

_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!e\.g)(?<!i\.e)(?<!etc)(?<!vs)(?<!Dr)(?<!Mr)(?<=[.!?])\s+(?=[A-Z0-9*\"'`\[])|\n+"
)
_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_JSON_LIKE_RE = re.compile(r'^\s*["{\[]|":\s*')

_PREFERENCE_RE = re.compile(
    r"\b(always use|never use|don't use|do not use|prefer to|prefer using|please remember|"
    r"remember that|our convention|we always|we never|must always|avoid using)\b",
    re.IGNORECASE,
)
_DECISION_RE = re.compile(
    r"\b(decided to|we chose|chosen architecture|migrated to|switched to|"
    r"standardize on|architecture decision:|we decided)\b",
    re.IGNORECASE,
)
_BUGFIX_RE = re.compile(
    r"\b(root cause was|root cause is|fixed by|the bug was|caused by|resolved by|workaround is)\b",
    re.IGNORECASE,
)
_TEST_BUILD_CMD_RE = re.compile(
    r"(?:^|\s|/)((?:pytest|uv run pytest|npm (?:run )?(?:test|build|lint)|"
    r"pnpm (?:test|build|lint)|yarn (?:test|build|lint)|cargo (?:test|build|check)|"
    r"go test|ruff check|mypy|vitest|playwright test)\b[^\n;&|\"']{0,200})"
)


def _compact_text(text: str, max_len: int) -> str:
    cleaned = _CODE_FENCE_RE.sub(" ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) <= max_len:
        return cleaned
    clipped = cleaned[: max_len - 3].rsplit(" ", 1)[0]
    return (clipped or cleaned[: max_len - 3]) + "..."


def _read_artifact_excerpt(brain_dir: Optional[Path], filename: str, max_len: int = 300) -> str:
    if not brain_dir:
        return ""
    candidate = brain_dir / filename
    if not candidate.is_file():
        return ""
    try:
        raw = candidate.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    lines = [
        line.lstrip("#- *").strip()
        for line in raw.splitlines()
        if line.strip() and not line.strip().startswith("```")
    ]
    return _compact_text(" ".join(lines[:5]), max_len) if lines else ""


def _clean_extracted_sentence(text: str) -> str:
    cleaned = re.sub(r"^\s*[-*•\d.)]+\s*", "", text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.replace("**", "")
    return cleaned.strip(" *")


def _extract_artifact_memories(brain_dir: Optional[Path]) -> list[dict[str, Any]]:
    """Mine concise decisions and completed milestones from walkthrough/plan artifacts."""
    if not brain_dir:
        return []
    out: list[dict[str, Any]] = []
    for fname, category, conf in (
        ("walkthrough.md", "architecture", 0.8),
        ("implementation_plan.md", "decision", 0.76),
    ):
        fpath = brain_dir / fname
        if not fpath.is_file():
            continue
        try:
            raw = _CODE_FENCE_RE.sub(" ", fpath.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        for raw_line in raw.splitlines():
            line = raw_line.lstrip("-* ").strip()
            line = _MD_LINK_RE.sub(r"\1", line)
            line = re.sub(r"\s+", " ", line).strip()
            if line.startswith("#") or len(line) < 28 or len(line) > 240:
                continue
            if _JSON_LIKE_RE.search(line) or line.endswith("?"):
                continue
            if re.match(r"^(?:\*\*)?(?:Current gap|Upgrade|Caveat|Note)\s*:", line, re.IGNORECASE):
                continue
            if _DECISION_RE.search(line) or _BUGFIX_RE.search(line) or _PREFERENCE_RE.search(line):
                out.append({"content": line, "category": category, "scope": "workspace", "confidence": conf})
                if len(out) >= 3:
                    return out
    return out


def _extract_command_memories(tool_commands: list[str], workspace_path: str) -> list[dict[str, Any]]:
    """Extract recurring build/test runner conventions observed in tool executions."""
    if not tool_commands:
        return []
    seen_cmds: dict[str, int] = {}
    for raw_cmd in tool_commands:
        if "<<" in raw_cmd or "\n" in raw_cmd:
            continue
        raw_cmd = canonical_command(raw_cmd, workspace_path)
        if len(raw_cmd) > 200:
            continue
        for match in _TEST_BUILD_CMD_RE.findall(raw_cmd):
            norm = canonical_command(match, workspace_path)
            if len(norm) >= 6:
                seen_cmds[norm] = seen_cmds.get(norm, 0) + 1
    out: list[dict[str, Any]] = []
    for cmd, count in sorted(seen_cmds.items(), key=lambda kv: kv[1], reverse=True)[:2]:
        if count >= 2 or any(k in cmd for k in ("pytest", "cargo test", "go test", "vitest", "npm test")):
            out.append(
                {
                    "content": f"Project verification command observed: `{cmd}`",
                    "category": "convention",
                    "scope": "workspace",
                    "confidence": 0.76,
                }
            )
    return out


def summarize_session(
    turns: list[dict[str, Any]],
    files_touched: list[str],
    *,
    brain_dir: Optional[Path] = None,
    existing_title: str = "",
    existing_preview: str = "",
    existing_open_tasks: str = "",
    task_plan: list[dict[str, str]] | None = None,
) -> dict[str, str]:
    """Build a compact structured summary from conversation turns and brain artifacts."""
    user_turns = [t["content"] for t in turns if t.get("role") == "user" and t.get("content")]
    assistant_turns = [
        t["content"]
        for t in turns
        if t.get("role") == "assistant"
        and t.get("content")
        and not t["content"].startswith("Tool actions on:")
    ]

    user_goal = ""
    if user_turns:
        first_goal = _compact_text(user_turns[0], 180)
        if len(user_turns) > 1:
            last_goal = _compact_text(user_turns[-1], 140)
            user_goal = first_goal if last_goal == first_goal else f"{first_goal} | Latest: {last_goal}"
        else:
            user_goal = first_goal
    elif existing_preview:
        user_goal = _compact_text(existing_preview, 180)

    walkthrough = _read_artifact_excerpt(brain_dir, "walkthrough.md", 240)
    plan = _read_artifact_excerpt(brain_dir, "implementation_plan.md", 200)
    if walkthrough:
        key_outcomes = walkthrough
    elif assistant_turns:
        key_outcomes = _compact_text(assistant_turns[-1], 240)
    elif plan:
        key_outcomes = plan
    else:
        key_outcomes = ""

    title = existing_title.strip()
    if not title and user_turns:
        title = _compact_text(user_turns[0], 72)

    parts: list[str] = []
    if user_goal:
        parts.append(f"Goal: {user_goal}")
    if key_outcomes:
        parts.append(f"Outcome: {key_outcomes}")
    plan_items = task_plan if task_plan is not None else checklist(brain_dir)
    open_tasks = open_summary(plan_items) if plan_items is not None else existing_open_tasks.strip()
    if open_tasks:
        parts.append(f"Open tasks: {open_tasks}")
    if files_touched:
        parts.append(f"Files: {', '.join(files_touched[:6])}")

    summary = " | ".join(parts)
    return {
        "title": title,
        "user_goal": user_goal,
        "key_outcomes": key_outcomes,
        "open_tasks": open_tasks,
        "summary": _compact_text(summary, 420),
    }


def _extract_memories_llm(
    turns: list[dict[str, Any]],
    *,
    llm_provider: str,
    llm_model: str,
    llm_url: str,
    max_items: int,
) -> list[dict[str, Any]]:
    """Optional background LLM distillation when configured by the user."""
    if not llm_provider or not turns:
        return []
    excerpt = "\n".join(
        f"{t['role'].upper()}: {t['content'][:500]}" for t in turns[-8:]
    )
    prompt = (
        "Extract at most 4 durable project facts, user preferences, architectural decisions, or bug root causes "
        "from this transcript excerpt. Return strict JSON array of objects with keys: "
        '{"content": "...", "category": "fact|decision|preference|bugfix|architecture|convention", "confidence": 0.85}. '
        "Skip examples, quotes, temporary instructions and unconfirmed suggestions.\n\n"
        + excerpt
    )
    try:
        if llm_provider in ("openai", "openai_compatible"):
            url = llm_url or "https://api.openai.com/v1/chat/completions"
            api_key = os.environ.get("OPENAI_API_KEY", "")
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            body = json.dumps(
                {
                    "model": llm_model or "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                }
            ).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw_json = json.loads(resp.read().decode("utf-8"))
            text = raw_json["choices"][0]["message"]["content"]
        elif llm_provider == "gemini":
            api_key = os.environ.get("GEMINI_API_KEY", "")
            if not api_key:
                return []
            model = llm_model or "gemini-2.5-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            body = json.dumps(
                {"contents": [{"parts": [{"text": prompt}]}]}
            ).encode("utf-8")
            req = urllib.request.Request(
                url, data=body, headers={"Content-Type": "application/json"}, method="POST"
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw_json = json.loads(resp.read().decode("utf-8"))
            text = raw_json["candidates"][0]["content"]["parts"][0]["text"]
        else:
            return []

        match = re.search(r"\[.*\]", text, re.DOTALL)
        if not match:
            return []
        parsed = json.loads(match.group(0))
        if not isinstance(parsed, list):
            return []
        out: list[dict[str, Any]] = []
        for item in parsed[:max_items]:
            if isinstance(item, dict) and isinstance(item.get("content"), str):
                c = item["content"].strip()
                if 16 <= len(c) <= 280:
                    out.append(
                        {
                            "content": c,
                            "category": str(item.get("category", "fact")),
                            "scope": "workspace",
                            "confidence": float(item.get("confidence", 0.85)),
                        }
                    )
        return out
    except (OSError, urllib.error.URLError, KeyError, IndexError, ValueError, json.JSONDecodeError):
        return []


def extract_memories(
    turns: list[dict[str, Any]],
    *,
    max_items: int = 6,
    brain_dir: Optional[Path] = None,
    tool_commands: Optional[list[str]] = None,
    workspace_path: str = "",
    llm_provider: str = "",
    llm_model: str = "",
    llm_url: str = "",
) -> list[dict[str, Any]]:
    """Extract durable facts from turns, artifacts, tool runs, and optional LLM pass."""
    candidates: list[dict[str, Any]] = []
    seen_lower: set[str] = set()

    def _add(item: dict[str, Any]) -> bool:
        sentence = item["content"].strip()
        low = sentence.lower()
        if is_example(sentence) or low in seen_lower:
            return False
        seen_lower.add(low)
        candidates.append(item)
        return len(candidates) >= max_items

    filtered_turns = []
    for turn in turns:
        role = turn.get("role", "")
        raw_content = str(turn.get("content", ""))
        if not raw_content:
            continue
        cleaned_block = _CODE_FENCE_RE.sub(" ", raw_content)
        cleaned_block = _MD_LINK_RE.sub(r"\1", cleaned_block)

        cleaned_block = "\n".join(
            line for line in cleaned_block.splitlines()
            if not is_example(_clean_extracted_sentence(line))
        )
        if cleaned_block.strip() and llm_provider:
            filtered_turns.append({**turn, "content": cleaned_block})
        for piece in _SENTENCE_SPLIT_RE.split(cleaned_block):
            sentence = _clean_extracted_sentence(piece)
            if len(sentence) < 24 or len(sentence) > 280:
                continue
            if sentence.endswith("?") or _JSON_LIKE_RE.search(sentence):
                continue
            if re.match(r"^(?:\*\*)?(?:Current gap|Upgrade|Caveat|Note)\s*:", sentence, re.IGNORECASE):
                continue

            category = ""
            confidence = 0.0
            if role == "user" and re.match(
                r"^correction:\s+[\w .-]{2,80}?(?: is | = |: )\S", sentence, re.I
            ):
                category = "decision"
                confidence = 0.9
            elif role == "user" and _PREFERENCE_RE.search(sentence):
                category = "preference"
                confidence = 0.85
            elif _BUGFIX_RE.search(sentence):
                category = "bugfix"
                confidence = 0.8
            elif _DECISION_RE.search(sentence):
                category = "decision"
                confidence = 0.78

            if category and _add(
                {
                    "content": sentence,
                    "category": category,
                    "scope": "workspace",
                    "confidence": confidence,
                }
            ):
                return candidates

    for art_item in _extract_artifact_memories(brain_dir):
        if _add(art_item):
            return candidates

    for cmd_item in _extract_command_memories(tool_commands or [], workspace_path):
        if _add(cmd_item):
            return candidates

    if llm_provider and len(candidates) < max_items:
        for llm_item in _extract_memories_llm(
            filtered_turns,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_url=llm_url,
            max_items=max_items - len(candidates),
        ):
            if _add(llm_item):
                return candidates

    return candidates
