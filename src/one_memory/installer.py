"""Idempotent, backup-safe installer/uninstaller for OneMemory across Antigravity, Claude Code, and Codex."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import MemoryConfig

_MARKER_START_MD = "<!-- one-memory:start -->"
_MARKER_END_MD = "<!-- one-memory:end -->"
_LEGACY_MARKER_START_MD = "<!-- antigravity-memory:start -->"
_LEGACY_MARKER_END_MD = "<!-- antigravity-memory:end -->"
_MARKER_START_TOML = "# one-memory:start"
_MARKER_END_TOML = "# one-memory:end"
_LEGACY_MARKER_START_TOML = "# antigravity-memory:start"
_LEGACY_MARKER_END_TOML = "# antigravity-memory:end"
_HOOK_CMD_IDENTIFIERS = (
    "one-memory",
    "one_memory",
    "antigravity-memory",
    "antigravity_memory",
    "plugin/scripts/hook.sh",
)

_SHARED_RULE_BODY = """## Shared Cross-Harness Memory (`one-memory`)

When `<ONE_MEMORY>` context appears in a conversation (or when resuming work across **Antigravity**, **Claude Code**, **Codex**, or other connected MCP harnesses):

1. **Ground prior context on disk:** Treat injected memories and past session summaries as reliable leads, not infallible truth — verify referenced file paths, symbols, or behaviors before editing.
2. **Keep lookups token-disciplined:**
   - For broad workspace recaps, synthesize from `<ONE_MEMORY>` plus **at most 1 `memory_list`** call.
   - Only when a specific topic is missing, run **1 focused `memory_search`** (`2–6` specific keywords). Reserve `memory_session_detail` for a single target `conversation_id`.
3. **Save durable learnings:** Call `memory_save` when the user states a lasting preference, convention, architectural decision, or non-obvious root cause so **all harnesses** stay on the same page. Pass `replaces_id` to supersede stale facts."""


def _now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _atomic_write_text(target: Path, content: str, *, default_mode: int = 0o644) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = target.stat().st_mode & 0o777 if target.exists() else default_mode
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _backup_if_exists(target: Path) -> str:
    if not target.is_file():
        return ""
    backup = target.with_name(f"{target.name}.one-memory-bak-{_now_stamp()}")
    shutil.copy2(target, backup)
    return str(backup)


def _strip_marker_blocks(text: str, marker_pairs: tuple[tuple[str, str], ...]) -> str:
    cleaned = text
    for start_m, end_m in marker_pairs:
        block_re = re.compile(
            rf"\n?{re.escape(start_m)}.*?{re.escape(end_m)}\n?",
            re.DOTALL,
        )
        cleaned = block_re.sub("\n", cleaned)
    return cleaned


def _is_our_hook_group(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    inner = entry.get("hooks")
    if isinstance(inner, list):
        for h in inner:
            if isinstance(h, dict):
                cmd = str(h.get("command", ""))
                if any(tok in cmd for tok in _HOOK_CMD_IDENTIFIERS):
                    return True
    cmd_top = str(entry.get("command", ""))
    return any(tok in cmd_top for tok in _HOOK_CMD_IDENTIFIERS)


def _merge_json_hooks(
    settings_path: Path,
    *,
    hook_script: Path,
    harness_arg: str,
    install: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    if settings_path.is_file():
        raw = settings_path.read_text(encoding="utf-8")
        data = json.loads(raw) if raw.strip() else {}
        if not isinstance(data, dict):
            raise ValueError(f"{settings_path} does not contain a JSON object")
    else:
        if not install:
            return {"path": str(settings_path), "changed": False}
        data = {}

    hooks_obj = data.setdefault("hooks", {})
    if not isinstance(hooks_obj, dict):
        raise ValueError(f"{settings_path} 'hooks' field is not a JSON object")

    events = ("SessionStart", "UserPromptSubmit", "Stop")
    changed = False
    for event in events:
        existing_list = hooks_obj.get(event)
        if existing_list is None:
            existing_list = []
        if not isinstance(existing_list, list):
            raise ValueError(f"{settings_path} hooks.{event} is not a list")

        filtered = [item for item in existing_list if not _is_our_hook_group(item)]
        if install:
            desired_entry = {
                "hooks": [
                    {
                        "type": "command",
                        "command": f'"{hook_script}" {event} {harness_arg}',
                        "timeout": 5,
                    }
                ]
            }
            new_list = filtered + [desired_entry]
        else:
            new_list = filtered

        if new_list != existing_list:
            changed = True
            if new_list:
                hooks_obj[event] = new_list
            else:
                hooks_obj.pop(event, None)

    if changed and not dry_run:
        _backup_if_exists(settings_path)
        _atomic_write_text(settings_path, json.dumps(data, indent=2) + "\n", default_mode=0o600)

    return {"path": str(settings_path), "changed": changed}


def _merge_claude_mcp(
    claude_json_path: Path,
    *,
    mcp_script: Path,
    install: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    if claude_json_path.is_file():
        raw = claude_json_path.read_text(encoding="utf-8")
        data = json.loads(raw) if raw.strip() else {}
        if not isinstance(data, dict):
            raise ValueError(f"{claude_json_path} does not contain a JSON object")
    else:
        if not install:
            return {"path": str(claude_json_path), "changed": False}
        data = {}

    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise ValueError(f"{claude_json_path} 'mcpServers' field is not a JSON object")

    desired = {
        "type": "stdio",
        "command": "/bin/sh",
        "args": ["-c", f'exec "{mcp_script}"'],
        "env": {"ONE_MEMORY_HARNESS": "claude-code"},
    }
    had_legacy = "antigravity-memory" in servers
    if had_legacy:
        servers.pop("antigravity-memory", None)
    current = servers.get("one-memory")
    changed = had_legacy
    if install:
        if current != desired:
            servers["one-memory"] = desired
            changed = True
    else:
        if "one-memory" in servers:
            servers.pop("one-memory")
            changed = True

    if changed and not dry_run:
        _backup_if_exists(claude_json_path)
        _atomic_write_text(claude_json_path, json.dumps(data, indent=2) + "\n", default_mode=0o600)

    return {"path": str(claude_json_path), "changed": changed}


def _toml_quote(value: str) -> str:
    return json.dumps(value)


def _merge_codex_toml(
    config_toml_path: Path,
    *,
    mcp_script: Path,
    install: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    existing_text = config_toml_path.read_text(encoding="utf-8") if config_toml_path.is_file() else ""
    if existing_text.strip():
        tomllib.loads(existing_text)  # Validate existing file before touching

    # Strip current and legacy marker-wrapped blocks
    cleaned = _strip_marker_blocks(
        existing_text,
        ((_MARKER_START_TOML, _MARKER_END_TOML), (_LEGACY_MARKER_START_TOML, _LEGACY_MARKER_END_TOML)),
    )

    # Also strip any unmarked [mcp_servers.one-memory] or legacy [mcp_servers.antigravity-memory] tables
    cleaned = re.sub(
        r"(?ms)^\[mcp_servers\.(?:one-memory|antigravity-memory)(?:\.env)?\]\n(?:(?!^\[).*\n?)*",
        "",
        cleaned,
    ).rstrip()

    if install:
        exec_cmd = f'exec "{mcp_script}"'
        block = "\n".join(
            [
                _MARKER_START_TOML,
                "[mcp_servers.one-memory]",
                'command = "/bin/sh"',
                f"args = [{_toml_quote('-c')}, {_toml_quote(exec_cmd)}]",
                "",
                "[mcp_servers.one-memory.env]",
                'ONE_MEMORY_HARNESS = "codex"',
                _MARKER_END_TOML,
            ]
        )
        new_text = (cleaned + "\n\n" + block + "\n") if cleaned else (block + "\n")
    else:
        new_text = (cleaned + "\n") if cleaned else ""

    if new_text.strip():
        tomllib.loads(new_text)

    changed = new_text != existing_text
    if changed and not dry_run:
        _backup_if_exists(config_toml_path)
        _atomic_write_text(config_toml_path, new_text, default_mode=0o600)

    return {"path": str(config_toml_path), "changed": changed}


def _merge_markdown_block(
    md_path: Path,
    *,
    install: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    existing = md_path.read_text(encoding="utf-8") if md_path.is_file() else ""
    stripped = _strip_marker_blocks(
        existing,
        ((_MARKER_START_MD, _MARKER_END_MD), (_LEGACY_MARKER_START_MD, _LEGACY_MARKER_END_MD)),
    ).rstrip()
    if install:
        wrapped = f"{_MARKER_START_MD}\n{_SHARED_RULE_BODY}\n{_MARKER_END_MD}"
        new_text = (stripped + "\n\n" + wrapped + "\n") if stripped else (wrapped + "\n")
    else:
        new_text = (stripped + "\n") if stripped else ""

    changed = new_text != existing
    if changed and not dry_run:
        if md_path.is_file():
            _backup_if_exists(md_path)
        _atomic_write_text(md_path, new_text, default_mode=0o644)
    return {"path": str(md_path), "changed": changed}


def _remove_if_symlink(link_path: Path, *, dry_run: bool = False) -> None:
    if link_path.is_symlink() and not dry_run:
        link_path.unlink()


def _ensure_symlink(link_path: Path, target_path: Path, *, install: bool = True, dry_run: bool = False) -> dict[str, Any]:
    if install:
        already_ok = link_path.is_symlink() and os.path.realpath(link_path) == os.path.realpath(target_path)
        if already_ok:
            return {"path": str(link_path), "changed": False}
        if not dry_run:
            link_path.parent.mkdir(parents=True, exist_ok=True)
            if link_path.is_symlink() or link_path.exists():
                if link_path.is_dir() and not link_path.is_symlink():
                    shutil.rmtree(link_path)
                else:
                    link_path.unlink()
            os.symlink(str(target_path), str(link_path))
        return {"path": str(link_path), "changed": True}
    else:
        if link_path.is_symlink() or link_path.exists():
            if not dry_run:
                if link_path.is_dir() and not link_path.is_symlink():
                    shutil.rmtree(link_path)
                else:
                    link_path.unlink()
            return {"path": str(link_path), "changed": True}
        return {"path": str(link_path), "changed": False}


def detect_available_harnesses(config: MemoryConfig) -> list[str]:
    """Detect which agent harnesses are present on the local machine."""
    found = ["antigravity"]
    if config.claude_home.is_dir() or shutil.which("claude"):
        found.append("claude")
    if config.codex_home.is_dir() or shutil.which("codex"):
        found.append("codex")
    return found


def resolve_harness_selection(raw_harnesses: list[str], config: MemoryConfig) -> list[str]:
    if not raw_harnesses or any(h.lower() == "auto" for h in raw_harnesses):
        return detect_available_harnesses(config)
    selected: list[str] = []
    for item in raw_harnesses:
        low = item.strip().lower()
        if low == "all":
            return ["antigravity", "claude", "codex"]
        if low in ("antigravity", "agy") and "antigravity" not in selected:
            selected.append("antigravity")
        elif low in ("claude", "claude-code", "claude_code") and "claude" not in selected:
            selected.append("claude")
        elif low in ("codex", "chatgpt", "chatgpt-codex", "openai-codex") and "codex" not in selected:
            selected.append("codex")
    return selected


def _resolve_claude_json_path(config: MemoryConfig) -> Path:
    if config.claude_home.name == ".claude":
        return config.claude_home.parent / ".claude.json"
    return config.claude_home / ".claude.json"


def apply_harness_install(
    repo_root: Path,
    config: MemoryConfig,
    harnesses: list[str],
    *,
    install: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Install or uninstall cross-harness hooks, MCP config, rules, and skills."""
    plugin_dir = repo_root / "plugin"
    hook_script = plugin_dir / "scripts" / "hook.sh"
    mcp_script = plugin_dir / "scripts" / "mcp-server.sh"
    skill_dir = plugin_dir / "skills" / "memory"

    if install and not dry_run:
        for script in (
            plugin_dir / "scripts" / "_resolve_env.sh",
            hook_script,
            mcp_script,
        ):
            # Skip scripts that are already executable: a Homebrew keg may
            # be read-only, and chmod there fails even when nothing changes.
            if script.exists() and (script.stat().st_mode & 0o111) != 0o111:
                os.chmod(script, (script.stat().st_mode & 0o777) | 0o111)

    report: dict[str, Any] = {
        "action": "install" if install else "uninstall",
        "dry_run": dry_run,
        "harnesses": {},
    }

    if "antigravity" in harnesses:
        agy_link = config.gemini_home / "config" / "plugins" / "one-memory"
        _remove_if_symlink(config.gemini_home / "config" / "plugins" / "antigravity-memory", dry_run=dry_run)
        report["harnesses"]["antigravity"] = {
            "plugin_symlink": _ensure_symlink(agy_link, plugin_dir, install=install, dry_run=dry_run)
        }

    if "claude" in harnesses:
        claude_json = _resolve_claude_json_path(config)
        claude_settings = config.claude_home / "settings.json"
        claude_md = config.claude_home / "CLAUDE.md"
        claude_skill = config.claude_home / "skills" / "one-memory"
        _remove_if_symlink(config.claude_home / "skills" / "antigravity-memory", dry_run=dry_run)
        report["harnesses"]["claude"] = {
            "mcp": _merge_claude_mcp(
                claude_json, mcp_script=mcp_script, install=install, dry_run=dry_run
            ),
            "hooks": _merge_json_hooks(
                claude_settings,
                hook_script=hook_script,
                harness_arg="claude",
                install=install,
                dry_run=dry_run,
            ),
            "rules": _merge_markdown_block(claude_md, install=install, dry_run=dry_run),
            "skill_symlink": _ensure_symlink(
                claude_skill, skill_dir, install=install, dry_run=dry_run
            ),
        }

    if "codex" in harnesses:
        codex_toml = config.codex_home / "config.toml"
        codex_hooks = config.codex_home / "hooks.json"
        codex_agents_md = config.codex_home / "AGENTS.md"
        codex_skill = config.codex_home / "skills" / "one-memory"
        _remove_if_symlink(config.codex_home / "skills" / "antigravity-memory", dry_run=dry_run)
        report["harnesses"]["codex"] = {
            "mcp": _merge_codex_toml(
                codex_toml, mcp_script=mcp_script, install=install, dry_run=dry_run
            ),
            "hooks": _merge_json_hooks(
                codex_hooks,
                hook_script=hook_script,
                harness_arg="codex",
                install=install,
                dry_run=dry_run,
            ),
            "rules": _merge_markdown_block(codex_agents_md, install=install, dry_run=dry_run),
            "skill_symlink": _ensure_symlink(
                codex_skill, skill_dir, install=install, dry_run=dry_run
            ),
        }

    return report
