"""Parsers for Antigravity, Claude Code, and OpenAI Codex transcript logs."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

from .config import clean_extracted_path, normalize_workspace_path
from .plans import open_summary, parse_plan

_USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_STRIP_BLOCKS_RE = re.compile(
    r"<(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE|ONE_MEMORY(?:\s+[^>]*)?|ANTIGRAVITY_MEMORY|"
    r"system-reminder|local-command-caveat|task-notification|environment_context|"
    r"INSTRUCTIONS|collaboration_mode|turn_aborted|permissions instructions)>.*?"
    r"</(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE|ONE_MEMORY|ANTIGRAVITY_MEMORY|"
    r"system-reminder|local-command-caveat|task-notification|environment_context|"
    r"INSTRUCTIONS|collaboration_mode|turn_aborted|permissions instructions)>",
    re.DOTALL,
)
_AGENTS_MD_HEADER_RE = re.compile(r"^\s*#\s*AGENTS\.md instructions\s*", re.MULTILINE)
_APPLY_PATCH_FILE_RE = re.compile(r"^\*\*\*\s+(?:Update|Add|Delete)\s+File:\s*(.+?)\s*$", re.MULTILINE)
_CODEX_EXEC_CMD_RE = re.compile(r"""exec_command\(\s*\{\s*cmd\s*:\s*(["'])(.*?)\1""")

_IGNORED_STEP_TYPES = {
    "SYSTEM_MESSAGE",
    "CONVERSATION_HISTORY",
    "CHECKPOINT",
    "GENERIC",
    "KNOWLEDGE_ARTIFACTS",
}
_PATH_ARG_KEYS = (
    "Path",
    "AbsolutePath",
    "TargetFile",
    "DirectoryPath",
    "SearchPath",
    "path",
    "file_path",
    "notebook_path",
)
_FILE_STEP_TYPES = {"VIEW_FILE", "CODE_ACTION", "LIST_DIRECTORY"}
_WRITE_TOOL_NAMES = {
    "write_file",
    "edit_file",
    "replace_file_content",
    "multi_replace_file_content",
    "Write",
    "Edit",
    "MultiEdit",
    "NotebookEdit",
}
_CLAUDE_WRITE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
_CLAUDE_READ_TOOLS = {"Read", "Grep", "Glob", "View"}
_CODEX_EXEC_TOOLS = {"exec", "exec_command", "shell", "shell_command", "local_shell"}
_CODEX_WRITE_TOOLS = {"write_file", "edit_file"}
_CODEX_READ_TOOLS = {"read_file", "view_file", "open_file"}
_NOISE_PATH_FRAGMENTS = (
    "/.gemini/",
    "/.claude/",
    "/.codex/",
    "/.system_generated/",
    "/__pycache__/",
    "/.pytest_cache/",
    "/node_modules/",
    "/.venv/",
)


@dataclass
class ParsedTranscript:
    """Clean representation of a transcript's user/assistant turns and touched files."""

    turns: list[dict[str, Any]] = field(default_factory=list)
    files_touched: list[str] = field(default_factory=list)
    tool_commands: list[str] = field(default_factory=list)
    max_step_index: int = -1
    step_count: int = 0
    created_at: str = ""
    last_modified_at: str = ""
    workspace_path: str = ""
    title: str = ""
    open_tasks: str = ""
    plan: list[dict[str, str]] | None = None
    plan_at: str = ""
    is_subagent: bool = False
    parent_conversation_id: str = ""
    is_external_import: bool = False


def chunk_text(text: str, max_chars: int = 1000, overlap: int = 150) -> list[str]:
    """Split long text into overlapping chunks without truncating trailing conclusions."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]
    chunks: list[str] = []
    start = 0
    total = len(cleaned)
    while start < total:
        end = min(total, start + max_chars)
        if end < total:
            split_at = cleaned.rfind("\n\n", start + max_chars // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind("\n", start + max_chars // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", start + max_chars // 2, end)
            if split_at > start:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total:
            break
        start = max(end - overlap, start + 1)
    return chunks


def indexed_chunks(text: str) -> list[str]:
    """Keep chunk numbering identical when indexing and displaying a hit."""
    chunks = chunk_text(text, max_chars=1000, overlap=150)
    return chunks if len(chunks) <= 4 else chunks[:2] + chunks[-2:]


def clean_user_content(raw: str) -> str:
    """Strip Antigravity, Claude Code, and Codex prompt wrappers and injected metadata."""
    if not raw:
        return ""
    match = _USER_REQ_RE.search(raw)
    text = match.group(1) if match else raw
    text = _STRIP_BLOCKS_RE.sub("", text)
    text = _AGENTS_MD_HEADER_RE.sub("", text)
    return text.strip()


def clean_assistant_content(raw: str) -> str:
    """Clean assistant text content while preserving code and Markdown decisions."""
    if not raw:
        return ""
    text = _STRIP_BLOCKS_RE.sub("", raw)
    return text.strip()


def _is_noise_path(path_str: str) -> bool:
    if not path_str:
        return True
    if path_str.startswith("/tmp/") or path_str.startswith("/private/tmp/"):
        return True
    return any(frag in path_str for frag in _NOISE_PATH_FRAGMENTS)


def _normalize_candidate_path(raw: str, base_ws: str = "") -> str:
    value = raw.strip()
    if not value:
        return ""
    if not value.startswith("/") and not value.startswith("file://") and base_ws:
        value = str(Path(base_ws) / value)
    norm = clean_extracted_path(value)
    if not norm or _is_noise_path(norm):
        return ""
    return norm


def _record_rel_paths(
    written_files: list[str],
    read_files: list[str],
    norm_ws: str,
    edited_ws_set: set[str],
    read_ws_set: set[str],
) -> list[str]:
    """Normalize absolute file paths relative to workspace and update session sets."""
    rel_files: list[str] = []
    for fpath in written_files:
        if norm_ws and fpath.startswith(norm_ws + "/"):
            rel = fpath[len(norm_ws) + 1 :]
            edited_ws_set.add(rel)
            rel_files.append(rel)
        elif not norm_ws:
            edited_ws_set.add(fpath)
            rel_files.append(fpath)

    for fpath in read_files:
        if norm_ws and fpath.startswith(norm_ws + "/"):
            rel = fpath[len(norm_ws) + 1 :]
            read_ws_set.add(rel)
            rel_files.append(rel)
        elif not norm_ws:
            read_ws_set.add(fpath)
            rel_files.append(fpath)
    return rel_files


def _iter_jsonl_lines(transcript_path: Path) -> Iterator[str]:
    """Stream lines from a .jsonl or .jsonl.zst transcript file safely."""
    if transcript_path.suffix == ".zst":
        try:
            proc = subprocess.Popen(
                ["zstd", "-dc", str(transcript_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    yield line
            finally:
                proc.stdout.close()
                proc.wait()
        except OSError:
            return
        return

    try:
        with open(transcript_path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                yield line
    except OSError:
        return


def _extract_paths_from_tool_calls(tool_calls: Any) -> tuple[list[str], list[str]]:
    if not isinstance(tool_calls, list):
        return [], []
    written: list[str] = []
    read: list[str] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        tool_name = str(call.get("name", ""))
        args = call.get("args")
        if not isinstance(args, dict):
            continue
        target = written if tool_name in _WRITE_TOOL_NAMES else read
        for key in _PATH_ARG_KEYS:
            val = args.get(key)
            if isinstance(val, str) and (val.startswith("/") or val.startswith("file://")):
                norm = clean_extracted_path(val)
                if norm and not _is_noise_path(norm):
                    target.append(norm)
    return written, read


def _extract_commands_from_tool_calls(tool_calls: Any) -> list[str]:
    if not isinstance(tool_calls, list):
        return []
    cmds: list[str] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        if call.get("name") != "run_command":
            continue
        args = call.get("args")
        if isinstance(args, dict) and isinstance(args.get("CommandLine"), str):
            cmd = args["CommandLine"].strip()
            if cmd:
                cmds.append(cmd)
    return cmds


def _load_full_step_map(full_path: Path, wanted_steps: set[int]) -> dict[int, dict[str, Any]]:
    if not wanted_steps or not full_path.is_file():
        return {}
    mapping: dict[int, dict[str, Any]] = {}
    try:
        with open(full_path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                idx = obj.get("step_index")
                if isinstance(idx, int) and idx in wanted_steps:
                    mapping[idx] = obj
                    if len(mapping) == len(wanted_steps):
                        break
    except OSError:
        return {}
    return mapping


def _parse_antigravity_transcript(
    transcript_path: Path,
    *,
    after_step_index: int = -1,
    workspace_path: str = "",
) -> ParsedTranscript:
    """Parse Antigravity transcript.jsonl cleanly, resolving truncated content from transcript_full.jsonl."""
    result = ParsedTranscript()
    if not transcript_path.is_file():
        return result

    raw_steps: list[dict[str, Any]] = []
    truncated_steps: set[int] = set()
    for line in _iter_jsonl_lines(transcript_path):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        raw_steps.append(obj)
        idx = obj.get("step_index")
        trunc = obj.get("truncated_fields") or []
        if isinstance(idx, int) and "content" in trunc:
            truncated_steps.add(idx)

    if not raw_steps:
        return result

    full_path = transcript_path.parent / "transcript_full.jsonl"
    full_map = _load_full_step_map(full_path, truncated_steps)

    norm_ws = normalize_workspace_path(workspace_path)
    edited_ws_set: set[str] = set()
    read_ws_set: set[str] = set()
    commands_list: list[str] = []

    for obj in raw_steps:
        step_idx = int(obj.get("step_index", len(raw_steps) - 1))
        created_at = str(obj.get("created_at", ""))
        if created_at and not result.created_at:
            result.created_at = created_at
        if created_at:
            result.last_modified_at = created_at
        if step_idx > result.max_step_index:
            result.max_step_index = step_idx
        result.step_count += 1

        step_type = str(obj.get("type", ""))
        source = str(obj.get("source", ""))
        if step_type in _IGNORED_STEP_TYPES or source == "SYSTEM":
            continue

        if step_idx in full_map:
            obj = full_map[step_idx]

        written_files, read_files = _extract_paths_from_tool_calls(obj.get("tool_calls"))
        if step_type in _FILE_STEP_TYPES and isinstance(obj.get("content"), str):
            for match in re.findall(r"(/[^\s\"'`:]+)", obj["content"]):
                norm_match = clean_extracted_path(match)
                if norm_match and "." in Path(norm_match).name and not _is_noise_path(norm_match):
                    read_files.append(norm_match)

        rel_files = _record_rel_paths(
            written_files, read_files, norm_ws, edited_ws_set, read_ws_set
        )

        if step_idx <= after_step_index:
            continue

        commands_list.extend(_extract_commands_from_tool_calls(obj.get("tool_calls")))

        if step_type == "USER_INPUT":
            text = clean_user_content(str(obj.get("content", "")))
            if text:
                result.turns.append(
                    {
                        "step_index": step_idx,
                        "role": "user",
                        "content": text,
                        "files": sorted(set(rel_files)),
                        "created_at": created_at,
                    }
                )
        elif step_type == "PLANNER_RESPONSE":
            text = clean_assistant_content(str(obj.get("content", "")))
            if text or rel_files:
                result.turns.append(
                    {
                        "step_index": step_idx,
                        "role": "assistant",
                        "content": text or f"Tool actions on: {', '.join(sorted(set(rel_files))[:6])}",
                        "files": sorted(set(rel_files)),
                        "created_at": created_at,
                    }
                )

    result.files_touched = sorted(edited_ws_set) + sorted(read_ws_set - edited_ws_set)
    result.tool_commands = commands_list
    return result


def _extract_claude_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    texts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            txt = block.get("text")
            if isinstance(txt, str) and txt.strip():
                texts.append(txt)
    return "\n".join(texts)


def _apply_plan(result: ParsedTranscript, args: dict[str, Any], timestamp: str) -> None:
    for key in ("plan", "todos", "items"):
        if key in args:
            plan = parse_plan(args[key])
            if plan is not None:
                result.plan = plan
                result.plan_at = timestamp
                result.open_tasks = open_summary(plan)
                return


def parse_claude_transcript(
    transcript_path: Path,
    *,
    after_step_index: int = -1,
    workspace_path: str = "",
) -> ParsedTranscript:
    """Parse a Claude Code session .jsonl log incrementally."""
    result = ParsedTranscript()
    if not transcript_path.is_file():
        return result

    if "/subagents/" in str(transcript_path):
        result.is_subagent = True

    norm_ws = normalize_workspace_path(workspace_path)
    edited_ws_set: set[str] = set()
    read_ws_set: set[str] = set()
    commands_list: list[str] = []

    for step_idx, raw_line in enumerate(_iter_jsonl_lines(transcript_path)):
        line = raw_line.strip()
        if not line:
            continue
        # Fast-skip huge non-conversational blob snapshots in multi-MB Claude logs
        if len(line) > 30000 and any(
            marker in line[:200]
            for marker in (
                '"api-request-blob"',
                '"file-history-snapshot"',
                '"data-flow-records"',
                '"api-request-shape"',
            )
        ):
            result.max_step_index = step_idx
            result.step_count += 1
            continue

        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue

        result.max_step_index = step_idx
        result.step_count += 1

        ts = str(obj.get("timestamp", ""))
        if ts and not result.created_at:
            result.created_at = ts
        if ts:
            result.last_modified_at = ts

        if not result.workspace_path and isinstance(obj.get("cwd"), str) and obj["cwd"].strip():
            result.workspace_path = normalize_workspace_path(obj["cwd"])
            if not norm_ws:
                norm_ws = result.workspace_path

        rec_type = str(obj.get("type", ""))
        if rec_type == "custom-title" and isinstance(obj.get("customTitle"), str):
            result.title = obj["customTitle"].strip()
            continue
        if rec_type == "agent-name" and isinstance(obj.get("agentName"), str) and not result.title:
            result.title = obj["agentName"].strip()
            continue
        if rec_type == "summary" and isinstance(obj.get("summary"), str) and not result.title:
            result.title = obj["summary"].strip()
            continue

        if obj.get("isSidechain") and not result.is_subagent and "/subagents/" in str(transcript_path):
            result.is_subagent = True

        if rec_type not in ("user", "assistant"):
            continue
        if obj.get("isMeta"):
            continue

        msg = obj.get("message")
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")

        written_files: list[str] = []
        read_files: list[str] = []
        line_cmds: list[str] = []

        if rec_type == "assistant" and isinstance(content, list):
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                tname = str(block.get("name", ""))
                inp = block.get("input")
                if not isinstance(inp, dict):
                    continue
                if tname == "Bash" and isinstance(inp.get("command"), str):
                    cmd = inp["command"].strip()
                    if cmd:
                        line_cmds.append(cmd)
                elif tname in ("TodoWrite", "mcp__ccd_turn__update_plan", "update_plan"):
                    _apply_plan(result, inp, ts)
                else:
                    target = (
                        written_files
                        if tname in _CLAUDE_WRITE_TOOLS
                        else (read_files if tname in _CLAUDE_READ_TOOLS else None)
                    )
                    if target is not None:
                        for key in _PATH_ARG_KEYS:
                            val = inp.get(key)
                            if isinstance(val, str) and val.strip():
                                norm_p = _normalize_candidate_path(val, norm_ws or result.workspace_path)
                                if norm_p:
                                    target.append(norm_p)

        rel_files = _record_rel_paths(
            written_files, read_files, norm_ws, edited_ws_set, read_ws_set
        )

        if step_idx <= after_step_index:
            continue

        commands_list.extend(line_cmds)

        if rec_type == "user":
            if isinstance(content, list) and all(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content
            ):
                continue
            text = clean_user_content(_extract_claude_text_blocks(content))
            if text:
                result.turns.append(
                    {
                        "step_index": step_idx,
                        "role": "user",
                        "content": text,
                        "files": sorted(set(rel_files)),
                        "created_at": ts,
                    }
                )
        elif rec_type == "assistant":
            text = clean_assistant_content(_extract_claude_text_blocks(content))
            if text or rel_files:
                result.turns.append(
                    {
                        "step_index": step_idx,
                        "role": "assistant",
                        "content": text or f"Tool actions on: {', '.join(sorted(set(rel_files))[:6])}",
                        "files": sorted(set(rel_files)),
                        "created_at": ts,
                    }
                )

    result.files_touched = sorted(edited_ws_set) + sorted(read_ws_set - edited_ws_set)
    result.tool_commands = commands_list
    return result


def _extract_codex_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") in ("input_text", "output_text", "text"):
            txt = item.get("text")
            if isinstance(txt, str) and txt.strip():
                parts.append(txt)
    return "\n".join(parts)


def parse_codex_transcript(
    transcript_path: Path,
    *,
    after_step_index: int = -1,
    workspace_path: str = "",
) -> ParsedTranscript:
    """Parse an OpenAI Codex CLI / Desktop rollout .jsonl or .jsonl.zst log incrementally."""
    result = ParsedTranscript()
    if not transcript_path.is_file():
        return result

    norm_ws = normalize_workspace_path(workspace_path)
    edited_ws_set: set[str] = set()
    read_ws_set: set[str] = set()
    commands_list: list[str] = []

    event_user_turns: list[dict[str, Any]] = []
    resp_user_turns: list[dict[str, Any]] = []
    other_turns: list[dict[str, Any]] = []
    has_assistant_in_turn = False

    for step_idx, raw_line in enumerate(_iter_jsonl_lines(transcript_path)):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue

        result.max_step_index = step_idx
        result.step_count += 1

        ts = str(obj.get("timestamp", ""))
        if ts and not result.created_at:
            result.created_at = ts
        if ts:
            result.last_modified_at = ts

        rec_type = str(obj.get("type", ""))
        payload = obj.get("payload")
        if not isinstance(payload, dict):
            continue

        if rec_type == "session_meta":
            cwd = str(payload.get("cwd", "")).strip()
            if cwd and not result.workspace_path:
                result.workspace_path = normalize_workspace_path(cwd)
                if not norm_ws:
                    norm_ws = result.workspace_path
            parent_tid = str(payload.get("parent_thread_id") or "").strip()
            if parent_tid:
                result.parent_conversation_id = parent_tid
                result.is_subagent = True
            source = payload.get("source")
            if isinstance(source, dict) and source.get("subagent"):
                result.is_subagent = True
            continue

        if rec_type == "turn_context":
            cwd = str(payload.get("cwd", "")).strip()
            if cwd and not result.workspace_path:
                result.workspace_path = normalize_workspace_path(cwd)
                if not norm_ws:
                    norm_ws = result.workspace_path
            continue

        if rec_type == "event_msg":
            ev_type = str(payload.get("type", ""))
            if ev_type == "task_started":
                turn_id = str(payload.get("turn_id", ""))
                if turn_id.startswith("external-import"):
                    result.is_external_import = True
                    return result
                has_assistant_in_turn = False
                continue
            if ev_type == "user_message":
                if step_idx <= after_step_index:
                    continue
                text = clean_user_content(str(payload.get("message", "")))
                if text:
                    event_user_turns.append(
                        {
                            "step_index": step_idx,
                            "role": "user",
                            "content": text,
                            "files": [],
                            "created_at": ts,
                        }
                    )
                continue
            if ev_type == "task_complete":
                msg_text = clean_assistant_content(str(payload.get("last_agent_message") or ""))
                if msg_text and not has_assistant_in_turn and step_idx > after_step_index:
                    other_turns.append(
                        {
                            "step_index": step_idx,
                            "role": "assistant",
                            "content": msg_text,
                            "files": [],
                            "created_at": ts,
                        }
                    )
                continue
            continue

        if rec_type != "response_item":
            continue

        pl_type = str(payload.get("type", ""))
        if pl_type == "message":
            role = str(payload.get("role", ""))
            if role == "developer":
                continue
            raw_text = _extract_codex_text_blocks(payload.get("content"))
            if raw_text.lstrip().startswith(("[external_agent_tool_call:", "[external_agent_tool_result]")):
                result.is_external_import = True
                return result
            if role == "user":
                if "Side conversation boundary." in raw_text:
                    result.is_subagent = True
                    continue
                if "# AGENTS.md instructions" in raw_text or "<environment_context>" in raw_text:
                    continue
                if step_idx <= after_step_index:
                    continue
                cleaned = clean_user_content(raw_text)
                if cleaned:
                    resp_user_turns.append(
                        {
                            "step_index": step_idx,
                            "role": "user",
                            "content": cleaned,
                            "files": [],
                            "created_at": ts,
                        }
                    )
            elif role == "assistant":
                has_assistant_in_turn = True
                if step_idx <= after_step_index:
                    continue
                cleaned = clean_assistant_content(raw_text)
                if cleaned:
                    other_turns.append(
                        {
                            "step_index": step_idx,
                            "role": "assistant",
                            "content": cleaned,
                            "files": [],
                            "created_at": ts,
                        }
                    )
            continue

        if pl_type in ("custom_tool_call", "function_call"):
            tname = str(payload.get("name", ""))
            raw_arg = payload.get("input") if pl_type == "custom_tool_call" else payload.get("arguments")
            parsed_arg: dict[str, Any] = {}
            if isinstance(raw_arg, dict):
                parsed_arg = raw_arg
            elif isinstance(raw_arg, str) and raw_arg.strip().startswith("{"):
                try:
                    loaded = json.loads(raw_arg)
                    if isinstance(loaded, dict):
                        parsed_arg = loaded
                except json.JSONDecodeError:
                    parsed_arg = {}

            written_files: list[str] = []
            read_files: list[str] = []
            line_cmds: list[str] = []
            base_ws = norm_ws or result.workspace_path

            if tname in ("update_plan", "mcp__ccd_turn__update_plan", "TodoWrite"):
                _apply_plan(result, parsed_arg, ts)
            elif tname == "apply_patch":
                patch_text = str(parsed_arg.get("patch") or raw_arg or "")
                for f_match in _APPLY_PATCH_FILE_RE.findall(patch_text):
                    norm_p = _normalize_candidate_path(f_match, base_ws)
                    if norm_p:
                        written_files.append(norm_p)
            elif tname in _CODEX_EXEC_TOOLS:
                cmd_val = parsed_arg.get("cmd") or parsed_arg.get("command")
                if isinstance(cmd_val, list):
                    cmd_val = " ".join(str(x) for x in cmd_val)
                if isinstance(cmd_val, str) and cmd_val.strip():
                    line_cmds.append(cmd_val.strip())
                elif isinstance(raw_arg, str):
                    for _, cmd_str in _CODEX_EXEC_CMD_RE.findall(raw_arg):
                        if cmd_str.strip():
                            line_cmds.append(cmd_str.strip())
            elif tname in _CODEX_WRITE_TOOLS or tname in _CODEX_READ_TOOLS:
                target = written_files if tname in _CODEX_WRITE_TOOLS else read_files
                for key in _PATH_ARG_KEYS:
                    val = parsed_arg.get(key)
                    if isinstance(val, str) and val.strip():
                        norm_p = _normalize_candidate_path(val, base_ws)
                        if norm_p:
                            target.append(norm_p)

            rel_files = _record_rel_paths(
                written_files, read_files, norm_ws, edited_ws_set, read_ws_set
            )
            if step_idx > after_step_index:
                commands_list.extend(line_cmds)
                if rel_files and not other_turns:
                    other_turns.append(
                        {
                            "step_index": step_idx,
                            "role": "assistant",
                            "content": f"Tool actions on: {', '.join(sorted(set(rel_files))[:6])}",
                            "files": sorted(set(rel_files)),
                            "created_at": ts,
                        }
                    )
                elif rel_files and other_turns:
                    last_turn = other_turns[-1]
                    if last_turn.get("role") == "assistant":
                        merged = sorted(set(last_turn.get("files", [])) | set(rel_files))
                        last_turn["files"] = merged

    chosen_users = event_user_turns if event_user_turns else resp_user_turns
    combined = sorted(chosen_users + other_turns, key=lambda t: int(t["step_index"]))
    result.turns = combined
    result.files_touched = sorted(edited_ws_set) + sorted(read_ws_set - edited_ws_set)
    result.tool_commands = commands_list
    return result


def sniff_transcript_format(transcript_path: Path) -> str:
    """Detect whether a transcript belongs to antigravity, claude-code, or codex."""
    path_str = str(transcript_path)
    if "/.claude/" in path_str:
        return "claude-code"
    if "/.codex/" in path_str or transcript_path.suffix == ".zst":
        return "codex"
    for line in _iter_jsonl_lines(transcript_path):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        t = str(obj.get("type", ""))
        if t in ("session_meta", "response_item", "event_msg", "turn_context"):
            return "codex"
        if "sessionId" in obj or t in ("queue-operation", "attachment", "user", "assistant"):
            return "claude-code"
        if "step_index" in obj or t in ("USER_INPUT", "PLANNER_RESPONSE", "SYSTEM_MESSAGE"):
            return "antigravity"
    return "antigravity"


def inspect_transcript_meta(transcript_path: Path, *, max_lines: int = 25) -> dict[str, Any]:
    """Quickly inspect the head of a Claude or Codex transcript without reading the whole file."""
    meta: dict[str, Any] = {
        "workspace_path": "",
        "conversation_id": "",
        "title": "",
        "is_subagent": "/subagents/" in str(transcript_path),
        "is_external_import": False,
        "created_at": "",
    }
    for idx, raw_line in enumerate(_iter_jsonl_lines(transcript_path)):
        if idx >= max_lines and meta["workspace_path"]:
            break
        line = raw_line.strip()
        if not line:
            continue
        if '"external-import-turn' in line or '"[external_agent_tool_call:' in line:
            meta["is_external_import"] = True
            return meta
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        ts = str(obj.get("timestamp", ""))
        if ts and not meta["created_at"]:
            meta["created_at"] = ts
        t = str(obj.get("type", ""))
        if t == "session_meta" and isinstance(obj.get("payload"), dict):
            pl = obj["payload"]
            if pl.get("cwd"):
                meta["workspace_path"] = normalize_workspace_path(str(pl["cwd"]))
            if pl.get("id"):
                meta["conversation_id"] = str(pl["id"])
            if pl.get("parent_thread_id"):
                meta["is_subagent"] = True
        elif t == "turn_context" and isinstance(obj.get("payload"), dict):
            pl = obj["payload"]
            if pl.get("cwd") and not meta["workspace_path"]:
                meta["workspace_path"] = normalize_workspace_path(str(pl["cwd"]))
        else:
            if obj.get("cwd") and not meta["workspace_path"]:
                meta["workspace_path"] = normalize_workspace_path(str(obj["cwd"]))
            if obj.get("sessionId") and not meta["conversation_id"]:
                meta["conversation_id"] = str(obj["sessionId"])
            if t == "custom-title" and obj.get("customTitle"):
                meta["title"] = str(obj["customTitle"]).strip()
            elif t == "agent-name" and obj.get("agentName") and not meta["title"]:
                meta["title"] = str(obj["agentName"]).strip()
    return meta


def parse_transcript(
    transcript_path: Path,
    *,
    after_step_index: int = -1,
    workspace_path: str = "",
    source_app: str = "",
) -> ParsedTranscript:
    """Parse an Antigravity, Claude Code, or Codex transcript log incrementally."""
    fmt = source_app.strip().lower()
    if not fmt:
        fmt = sniff_transcript_format(transcript_path)
    if fmt in ("claude", "claude-code"):
        return parse_claude_transcript(
            transcript_path,
            after_step_index=after_step_index,
            workspace_path=workspace_path,
        )
    if fmt in ("codex", "chatgpt-codex"):
        return parse_codex_transcript(
            transcript_path,
            after_step_index=after_step_index,
            workspace_path=workspace_path,
        )
    return _parse_antigravity_transcript(
        transcript_path,
        after_step_index=after_step_index,
        workspace_path=workspace_path,
    )


def infer_brain_dir(transcript_path: Path) -> Optional[Path]:
    """Return the conversation brain directory for a transcript.jsonl path if structured as brain/<id>/..."""
    if (
        transcript_path.parent.name == "logs"
        and transcript_path.parent.parent.name == ".system_generated"
    ):
        return transcript_path.parent.parent.parent
    return None
