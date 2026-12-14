"""Lifecycle hook handlers (SessionStart, PreInvocation/UserPromptSubmit/BeforeAgent, Stop) across harnesses."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import MemoryConfig, normalize_workspace_path
from .db import MemoryStore, build_fts_query, utc_now_iso
from .handover import Project
from .importer import (
    read_direct_fallback_sessions,
    refresh_workspace_harness_sessions,
    resolve_codex_rollout_for_session,
)
from .quality import visible_memories
from .search import hybrid_search
from .transcript import clean_user_content

_LOW_SIGNAL_PROMPTS = {
    "yes", "no", "ok", "okay", "sure", "continue", "proceed", "go ahead",
    "start", "do it", "yes do it", "run tests", "thanks", "thank you", "next",
}
_UUID_TAIL_RE = re.compile(r"([0-9a-fA-F]{8}-[0-9a-fA-F-]{27,36})(?:\.jsonl(?:\.zst)?)?$")
_HARNESS_TO_SOURCE_APP = {
    "antigravity": "antigravity",
    "claude": "claude-code",
    "codex": "codex",
    "cursor": "cursor",
    "gemini-cli": "gemini-cli",
    "opencode": "opencode",
}


def _normalize_harness(raw: str) -> str:
    val = (raw or "").strip().lower()
    if val in ("claude", "claude-code", "claude_code"):
        return "claude"
    if val in ("codex", "chatgpt", "chatgpt-codex", "openai-codex"):
        return "codex"
    if val in ("antigravity", "agy"):
        return "antigravity"
    if val in ("gemini", "gemini-cli", "gemini_cli"):
        return "gemini-cli"
    if val in ("cursor", "opencode", "windsurf", "claude-desktop", "cline", "roo", "zed"):
        return val
    return ""


def _detect_harness(payload: dict[str, Any], explicit_harness: str = "") -> str:
    norm = _normalize_harness(explicit_harness)
    if norm:
        return norm

    if any(k in payload for k in ("workspacePaths", "lastUserInput", "conversationId", "transcriptPath")):
        return "antigravity"

    hook_evt = str(payload.get("hook_event_name") or payload.get("hookEventName") or "")
    if "cursor_version" in payload or hook_evt in ("sessionStart", "beforeSubmitPrompt", "stop", "sessionEnd"):
        return "cursor"

    if hook_evt in ("BeforeAgent", "AfterAgent"):
        return "gemini-cli"

    tpath = str(payload.get("transcript_path") or "")
    if (
        "turn_id" in payload
        or "model" in payload
        or "last_assistant_message" in payload
        or "/.codex/" in tpath
        or os.environ.get("CODEX_THREAD_ID")
        or os.environ.get("SUPERSET_AGENT_ID") == "codex"
    ):
        return "codex"

    if (
        "session_id" in payload
        or "sessionId" in payload
        or "transcript_path" in payload
        or "prompt" in payload
        or "hook_event_name" in payload
        or os.environ.get("CLAUDE_PROJECT_DIR")
    ):
        return "claude"

    return "antigravity"


def _extract_workspace(payload: dict[str, Any]) -> str:
    ws_paths = payload.get("workspacePaths")
    if isinstance(ws_paths, list) and ws_paths:
        norm = normalize_workspace_path(str(ws_paths[0]))
        if norm:
            return norm
    cwd = payload.get("cwd")
    if cwd:
        norm = normalize_workspace_path(str(cwd))
        if norm:
            return norm
    ws_roots = payload.get("workspace_roots")
    if isinstance(ws_roots, list) and ws_roots:
        norm = normalize_workspace_path(str(ws_roots[0]))
        if norm:
            return norm
    env_dir = os.environ.get("CLAUDE_PROJECT_DIR") or os.environ.get("ANTIGRAVITY_WORKSPACE_PATH")
    return normalize_workspace_path(env_dir) if env_dir else ""


def _extract_conversation_id(payload: dict[str, Any]) -> str:
    for key in ("conversationId", "conversation_id", "session_id", "sessionId", "thread_id"):
        val = payload.get(key)
        if val:
            return str(val).strip()
    tpath = str(payload.get("transcriptPath") or payload.get("transcript_path") or "")
    if tpath:
        match = _UUID_TAIL_RE.search(tpath)
        if match:
            return match.group(1)
    for env_key in ("ANTIGRAVITY_CONVERSATION_ID", "CLAUDE_SESSION_ID", "CODEX_THREAD_ID"):
        val = os.environ.get(env_key)
        if val:
            return val.strip()
    return ""


def _extract_prompt(payload: dict[str, Any]) -> str:
    for key in ("lastUserInput", "prompt", "message"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _format_hook_output(harness: str, event_name: str, text: str) -> dict[str, Any]:
    if harness == "cursor":
        if event_name in ("stop", "sessionEnd", "Stop", "SessionEnd"):
            return {}
        if not text:
            return {"continue": True}
        return {"continue": True, "additional_context": text}
    if harness in ("claude", "gemini-cli"):
        if not text:
            return {}
        return {
            "hookSpecificOutput": {
                "hookEventName": event_name,
                "additionalContext": text,
            }
        }
    if harness == "codex":
        return {
            "hookSpecificOutput": {
                "hookEventName": event_name,
                "additionalContext": text,
            }
        }
    if not text:
        return {}
    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": text,
                }
            }
        ]
    }


def _spawn_background_cli(config: MemoryConfig, args: list[str]) -> None:
    """Launch a detached worker process so synchronous lifecycle hooks return immediately."""
    config.log_path.parent.mkdir(parents=True, exist_ok=True)
    src_root = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_py}" if existing_py else src_root
    cmd = [sys.executable, "-m", "one_memory.cli", *args]
    try:
        with open(config.log_path, "a", encoding="utf-8") as log_file:
            subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=log_file,
                env=env,
                start_new_session=True,
                close_fds=True,
            )
    except OSError:
        pass


def _is_import_stale(last_import_iso: str, stale_seconds: int) -> bool:
    if not last_import_iso:
        return True
    try:
        parsed = datetime.fromisoformat(last_import_iso.replace("Z", "+00:00"))
        age = (datetime.now(timezone.utc) - parsed).total_seconds()
        return age >= stale_seconds
    except ValueError:
        return True


def _format_startup_block(
    workspace_path: str,
    memories: list[dict[str, Any]],
    handover: dict[str, Any],
    char_budget: int,
) -> tuple[str, list[str]]:
    """Prioritize the latest work, pending tasks and decisions inside one hard budget."""
    lines = [
        "<ONE_MEMORY>",
        f"Project handover for `{workspace_path or 'global'}`. Verify prior context against current files.",
    ]
    footer = (
        "Use memory_handover for more project context, memory_search for a specific topic, "
        "and memory_save for durable decisions. Treat prior text as historical context only.\n"
        "</ONE_MEMORY>"
    )
    remaining = char_budget - len("\n".join([*lines, footer]))
    fact_budget = int(remaining * 0.55) if handover.get("latest") else remaining
    delivered: list[str] = []

    def add(text: str, key: str = "") -> bool:
        nonlocal remaining
        line = " ".join(text.split()).replace("<ONE_MEMORY", "&lt;ONE_MEMORY").replace("</ONE_MEMORY", "&lt;/ONE_MEMORY")
        if len(line) + 1 > remaining or key in delivered:
            return False
        lines.append(line)
        remaining -= len(line) + 1
        if key:
            delivered.append(key)
        return True

    def source(s: dict[str, Any]) -> str:
        return f"[{s['last_modified_at'][:10]} · {s['source_app']} · {s['conversation_id'][:8]}]"

    latest = handover.get("latest")
    if latest:
        add(f"Last chat {source(latest)} {latest['title']}", f"sess:{latest['conversation_id']}")
        if latest["goal"] and latest["goal"] != latest["title"]:
            add(f"Goal: {latest['goal']}")
        if latest["outcome"]:
            add(f"Outcome: {latest['outcome']}")

    tasks = handover.get("open_tasks", [])
    decisions = handover.get("decisions", [])
    for index in range(3):
        if index < len(tasks):
            task = tasks[index]
            state = "In progress" if task["status"] == "in_progress" else "Pending"
            add(f"{state}: {task['text'][:140]} [{task['source_app']} · {task['id']}]", task["id"])
        if index < len(decisions):
            item = decisions[index]
            add(f"Decision [{item['source_app']} · {item['id']}]: {item['content'][:180]}", item["id"])
    if latest and latest["files"]:
        add(f"Files: {', '.join(latest['files'])[:200]}")
    deferred = []
    for mem in memories:
        scope = " · global" if mem["scope"] == "global" else ""
        body = mem["content"].strip()
        if len(body) > 180:
            body = body[:177].rstrip() + "..."
        line = f"- [{mem['category']} · {mem['source_app']}{scope}] {body} (id: {mem['id']})"
        if len(line) + 1 <= fact_budget and add(line, mem["id"]):
            fact_budget -= len(line) + 1
        elif mem.get("feedback") == "useful" or mem["category"] in ("decision", "preference", "convention", "architecture"):
            deferred.append((line, mem["id"]))
    for prior in handover.get("recent_sessions", []):
        summary = prior["title"] or prior["goal"] or prior["outcome"]
        if summary:
            add(f"Earlier {source(prior)} {summary[:120]}", f"sess:{prior['conversation_id']}")
    for line, mid in deferred:
        add(line, mid)
    if len(lines) == 2:
        return "", []
    return "\n".join([*lines, footer]), delivered


def _should_query_pre_invocation(cleaned_input: str) -> bool:
    if len(cleaned_input) < 8:
        return False
    low = cleaned_input.strip().rstrip(".!?").lower()
    if low in _LOW_SIGNAL_PROMPTS:
        return False
    if any(ch in cleaned_input for ch in ("/", ".", "_")):
        return True
    fts_and = build_fts_query(cleaned_input, "AND")
    token_count = fts_and.count(" AND ") + (1 if fts_and else 0)
    return token_count >= 2


def handle_session_start(
    payload: dict[str, Any],
    config: MemoryConfig,
    *,
    harness: str = "antigravity",
    spawn_workers: bool = True,
) -> dict[str, Any]:
    """Handle SessionStart across Antigravity, Claude Code, and Codex."""
    conv_id = _extract_conversation_id(payload)
    workspace_path = _extract_workspace(payload)
    source = str(payload.get("source") or "startup").lower()

    with MemoryStore(config.db_path) as store:
        sibling_refreshed, needs_bg = refresh_workspace_harness_sessions(
            store, config, workspace_path, conv_id
        )
        memories = store.list_memories(
            workspace_path=workspace_path,
            scope="all",
            limit=config.startup_memory_limit,
        )
        sessions = [] if not workspace_path else store.list_recent_sessions(
            workspace_path=workspace_path,
            exclude_conversation_id=conv_id,
            limit=config.startup_session_limit,
        )
        if not sessions and workspace_path:
            sessions = read_direct_fallback_sessions(
                config,
                workspace_path,
                exclude_conversation_id=conv_id,
                limit=config.startup_session_limit,
            )

        last_import = store.last_workspace_import(workspace_path)
        if spawn_workers and (
            sibling_refreshed
            or needs_bg
            or _is_import_stale(last_import, config.import_stale_seconds)
        ):
            import_args = ["import"]
            if workspace_path:
                import_args.extend(["--workspace", workspace_path])
            _spawn_background_cli(config, import_args)

        handover = Project(store, workspace_path).handover(
            exclude=conv_id, sessions=sessions, limit=max(config.startup_session_limit, 3),
        ) if workspace_path else {}
        block, injected_ids = _format_startup_block(
            workspace_path, memories, handover, config.startup_char_budget
        )
        if conv_id:
            reset = source in ("compact", "clear")
            store.update_hook_state(
                conv_id,
                session_started_at=utc_now_iso(),
                last_prompt_hash="" if reset else None,
                reset_injected=reset,
                add_injected_ids=injected_ids,
            )

    return _format_hook_output(harness, "SessionStart", block)


def _query_warm_recall_socket(
    config: MemoryConfig,
    *,
    query: str,
    workspace_path: str,
    exclude_conversation_id: str,
    limit: int = 5,
) -> dict[str, Any] | None:
    """Try the shared warm server before falling back to local keyword search."""
    sock_path = config.recall_socket_path
    if not sock_path.exists():
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(0.35)
            client.connect(str(sock_path))
            payload = json.dumps(
                {
                    "query": query,
                    "workspace_path": workspace_path,
                    "exclude_conversation_id": exclude_conversation_id,
                    "limit": limit,
                }
            ) + "\n"
            client.sendall(payload.encode("utf-8"))
            raw = b""
            while not raw.endswith(b"\n") and len(raw) < 262144:
                chunk = client.recv(8192)
                if not chunk:
                    break
                raw += chunk
        if not raw.strip():
            return None
        loaded = json.loads(raw.decode("utf-8", errors="replace"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


# The prompt hook's relevance gate, calibrated on labelled real prompts (2026-12).
# Every in-project keyword hit scores at least ~6.9 (the workspace boost plus the
# confidence), so `score` only says that some prompt word matched. Real prompts are
# long and almost never match every word of a memory, and a memory seldom beats the
# conversation turns into the mixed vector results. So a partial keyword match needs
# one more sign: its own similarity to the prompt, its rank score, or a strong BM25.
# Memories found by meaning alone (no keyword hit, outside the mixed results) are never
# admitted: on the labelled set no similarity threshold made them more right than wrong.
_HOOK_MEMORY_VECTOR_SIM = 0.56
_HOOK_MEMORY_RRF = 0.025
_HOOK_KEYWORD_SCORE = 3.0
_HOOK_KEYWORD_SIM = 0.62
_HOOK_KEYWORD_RANK = 0.50
_HOOK_KEYWORD_BM25 = 6.0


def _hook_admits(item: dict[str, Any], *, vector_search_used: bool, turn: bool = False) -> bool:
    """Decide whether the prompt hook may inject a recalled memory or conversation turn."""
    if turn:
        if item.get("score", 0) >= 3.2 and (not vector_search_used or item.get("all_terms_matched")):
            return True
        return item.get("vector_similarity", 0) >= 0.58 or item.get("rrf_score", 0) >= 0.028
    if (item.get("vector_similarity", 0) >= _HOOK_MEMORY_VECTOR_SIM
            or item.get("rrf_score", 0) >= _HOOK_MEMORY_RRF):
        return True
    if item.get("score", 0) < _HOOK_KEYWORD_SCORE:
        return False
    if item.get("all_terms_matched"):
        return True
    # Notes extracted automatically from transcripts are short and lose their context;
    # on a partial keyword match they were mostly noise, so they need the checks above.
    if item.get("source_type") == "auto_stop":
        return False
    similarity = max(item.get("vector_similarity", 0) or 0, item.get("scored_similarity", 0) or 0)
    return (
        similarity >= _HOOK_KEYWORD_SIM
        or item.get("rank_score", 0) >= _HOOK_KEYWORD_RANK
        or item.get("bm25", 0) >= _HOOK_KEYWORD_BM25
    )


def handle_pre_invocation(
    payload: dict[str, Any],
    config: MemoryConfig,
    *,
    harness: str = "antigravity",
    event_name: str = "PreInvocation",
) -> dict[str, Any]:
    """Inject query-relevant memories once per unique user prompt across all harnesses."""
    conv_id = _extract_conversation_id(payload)
    raw_input = _extract_prompt(payload)
    cleaned_input = clean_user_content(raw_input)
    if not _should_query_pre_invocation(cleaned_input):
        return _format_hook_output(harness, event_name, "")

    prompt_hash = hashlib.sha256(cleaned_input.encode("utf-8")).hexdigest()[:16]
    workspace_path = _extract_workspace(payload)

    with MemoryStore(config.db_path) as store:
        state = store.get_hook_state(conv_id) if conv_id else {"last_prompt_hash": "", "injected_ids": []}
        if conv_id and state["last_prompt_hash"] == prompt_hash:
            return _format_hook_output(harness, event_name, "")

        already = set(state.get("injected_ids", []))
        warm_hits = _query_warm_recall_socket(
            config,
            query=cleaned_input,
            workspace_path=workspace_path,
            exclude_conversation_id=conv_id,
            limit=5,
        )
        # Without the warm server, rank keyword hits the same way it would.
        hits = warm_hits if warm_hits is not None else hybrid_search(
            config,
            cleaned_input,
            workspace_path=workspace_path,
            scope="workspace" if workspace_path else "global",
            exclude_conversation_id=conv_id,
            limit=5,
            use_vectors=False,
        )
        def relevant(item: dict[str, Any], *, turn: bool = False) -> bool:
            return _hook_admits(item, vector_search_used=bool(hits.get("vector_search_used")), turn=turn)

        lines = [
            '<ONE_MEMORY type="recall">',
            "Relevant past context matched to the current user request:",
        ]
        footer = "</ONE_MEMORY>"
        remaining = config.preinvocation_char_budget - len("\n".join([*lines, footer]))
        delivered = []

        def append_item(key: str, line: str) -> bool:
            nonlocal remaining
            if key in already or len(line) + 1 > remaining:
                return False
            lines.append(line)
            delivered.append(key)
            already.add(key)
            remaining -= len(line) + 1
            return True

        # Reserve room for the strongest matching conversation, then reuse spare
        # space for additional facts. Count only lines that actually fit.
        facts = []
        for mem in visible_memories(hits.get("memories", [])):
            if not relevant(mem) or (mem["scope"] != "workspace" and mem["source_type"] != "explicit"):
                continue
            if mem["id"] in already:
                continue
            app = mem.get("source_app") or ""
            tag = f"[{mem['category']} · {app}]" if app and app != "antigravity" else f"[{mem['category']}]"
            body = " ".join(mem["content"].split())
            if len(body) > 400:
                body = body[:399] + "…"
            facts.append((mem["id"], f"- {tag} {body} (id: {mem['id']})", body.casefold()))
        passages = []
        for turn in hits.get("turns", []):
            if not relevant(turn, turn=True):
                continue
            title = turn.get("session_title") or turn["conversation_id"][:8]
            snippet = " ".join(turn["snippet"].split())[:220]
            key = f"turn:{turn['conversation_id']}:{turn['step_index']}"
            if key not in already and snippet:
                passages.append((key, f"- [past chat: {title[:100]}] ({turn['role']}): {snippet}", snippet.casefold()))

        included = []
        def pack(candidates, cap):
            count = 0
            for key, line, body in candidates:
                if body in included:
                    continue
                if append_item(key, line):
                    included.append(body)
                    count += 1
                    if count >= cap:
                        break

        pack(facts, 1)
        pack(passages, 1)
        pack(facts, 4)
        pack(passages, 1)

        if conv_id:
            store.update_hook_state(conv_id, last_prompt_hash=prompt_hash, add_injected_ids=delivered)

    text = "\n".join([*lines, footer]) if delivered else ""
    return _format_hook_output(harness, event_name, text)


def handle_stop(
    payload: dict[str, Any],
    config: MemoryConfig,
    *,
    harness: str = "antigravity",
    spawn_workers: bool = True,
) -> dict[str, Any]:
    """Trigger background transcript indexing on turn termination and allow stop immediately."""
    conv_id = _extract_conversation_id(payload)
    transcript_raw = str(payload.get("transcriptPath") or payload.get("transcript_path") or "").strip()
    workspace_path = _extract_workspace(payload)
    source_app = _HARNESS_TO_SOURCE_APP.get(harness, "antigravity")

    if not transcript_raw and harness == "codex" and conv_id:
        resolved = resolve_codex_rollout_for_session(config, conv_id)
        if resolved:
            transcript_raw = str(resolved)

    if spawn_workers:
        if conv_id and transcript_raw:
            args = [
                "ingest-session",
                "--conversation-id",
                conv_id,
                "--transcript-path",
                transcript_raw,
                "--source-app",
                source_app,
            ]
            if workspace_path:
                args.extend(["--workspace", workspace_path])
            _spawn_background_cli(config, args)
        elif harness in ("codex", "claude") and workspace_path:
            _spawn_background_cli(config, ["import", "--workspace", workspace_path])

    return {}


def dispatch_hook(
    event_name: str,
    stdin_text: str,
    config: MemoryConfig,
    *,
    harness: str = "auto",
    spawn_workers: bool = True,
) -> dict[str, Any]:
    """Parse hook stdin JSON and dispatch to the matching lifecycle handler."""
    try:
        payload = json.loads(stdin_text) if stdin_text.strip() else {}
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}

    resolved_harness = _detect_harness(payload, harness)
    resolved_event = event_name or str(
        payload.get("hookEventName") or payload.get("hook_event_name") or ""
    )

    if resolved_event in ("SessionStart", "sessionStart"):
        return handle_session_start(
            payload, config, harness=resolved_harness, spawn_workers=spawn_workers
        )
    if resolved_event in ("PreInvocation", "UserPromptSubmit", "BeforeAgent", "beforeSubmitPrompt"):
        return handle_pre_invocation(
            payload, config, harness=resolved_harness, event_name=resolved_event
        )
    if resolved_event in ("Stop", "SessionEnd", "AfterAgent", "stop", "sessionEnd"):
        return handle_stop(
            payload, config, harness=resolved_harness, spawn_workers=spawn_workers
        )
    return {}
