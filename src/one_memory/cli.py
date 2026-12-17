"""Command-line interface for OneMemory hooks, MCP server, indexing, and multi-harness setup."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Optional

from . import __version__
from .config import MemoryConfig, normalize_workspace_path
from .db import VALID_CATEGORIES, VALID_SCOPES, MemoryStore
from .handover import Project
from .plans import STATES
from .hooks import dispatch_hook
from .importer import import_all_surfaces, index_single_session, sync_pending_vectors
from .installer import apply_harness_install, resolve_harness_selection
from .mcp_server import serve_stdio
from .search import hybrid_search
from .vector_store import ZvecVectorStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="one-memory",
        description="OneMemory: local persistent cross-harness workspace memory across AI coding agents.",
    )
    parser.add_argument("--db", help="Override SQLite memory database path.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    hook_p = sub.add_parser("hook", help="Handle a lifecycle hook via stdin/stdout JSON.")
    hook_p.add_argument(
        "event",
        nargs="?",
        default="",
        choices=[
            "",
            "SessionStart",
            "PreInvocation",
            "UserPromptSubmit",
            "BeforeAgent",
            "AfterAgent",
            "Stop",
            "SessionEnd",
            "sessionStart",
            "beforeSubmitPrompt",
            "stop",
            "sessionEnd",
        ],
    )
    hook_p.add_argument(
        "--harness",
        default="auto",
        choices=[
            "auto",
            "antigravity",
            "claude",
            "claude-code",
            "codex",
            "chatgpt-codex",
            "cursor",
            "gemini",
            "gemini-cli",
            "opencode",
        ],
        help="Target harness protocol (default: auto-detect from payload).",
    )

    sub.add_parser("mcp", help="Run the stdio JSON-RPC 2.0 MCP server.")

    imp_p = sub.add_parser("import", help="Import conversations across Antigravity, Claude Code, and Codex.")
    imp_p.add_argument("--workspace", default="", help="Optional workspace path filter.")
    imp_p.add_argument(
        "--surface",
        action="append",
        default=[],
        choices=["antigravity", "claude-code", "codex"],
        help="Optional harness surface filter (repeatable).",
    )
    imp_p.add_argument("--no-vectors", action="store_true", help="Skip zvec vector embedding sync.")
    imp_p.add_argument("--limit", type=int, default=0, help="Max sessions to index.")

    ing_p = sub.add_parser("ingest-session", help="Index one transcript file.")
    ing_p.add_argument("--conversation-id", required=True)
    ing_p.add_argument("--transcript-path", required=True)
    ing_p.add_argument("--workspace", default="")
    ing_p.add_argument("--source-app", default="antigravity")
    ing_p.add_argument("--no-vectors", action="store_true")

    search_p = sub.add_parser("search", help="Search workspace and global memory.")
    search_p.add_argument("query")
    search_p.add_argument("--workspace", default="")
    search_p.add_argument("--scope", default="all", choices=["all", "workspace", "global"])
    search_p.add_argument("--category", default="")
    search_p.add_argument("--limit", type=int, default=8)
    search_p.add_argument("--no-vectors", action="store_true")

    handover = sub.add_parser("handover", help="Show current project context and unfinished work.")
    decisions = sub.add_parser("decisions", help="Show current and superseded decisions in this project.")
    task = sub.add_parser("task", help="List tasks or set a task status by ID or text.")
    for command in (handover, decisions, task):
        command.add_argument("--workspace", default=".", help="Project directory (default: cwd).")
    handover.add_argument("--limit", type=int, default=5)
    decisions.add_argument("--memory-id", default="", help="Only show this decision and its revisions.")
    task.add_argument("--status", choices=STATES)
    task.add_argument("--text", default="")
    task.add_argument("--id", default="")
    task.add_argument("--source-app", default="cli")

    save_p = sub.add_parser("save", help="Save an explicit memory.")
    save_p.add_argument("content")
    save_p.add_argument("--workspace", default=".")
    save_p.add_argument("--replaces-id", default="")
    save_p.add_argument("--category", default="fact", choices=list(VALID_CATEGORIES))
    save_p.add_argument("--scope", default="workspace", choices=list(VALID_SCOPES))
    save_p.add_argument("--source-app", default="antigravity")
    save_p.add_argument("--tag", action="append", default=[])
    save_p.add_argument("--no-vectors", action="store_true")

    forget_p = sub.add_parser("forget", help="Delete a memory by ID.")
    forget_p.add_argument("memory_id")
    forget_p.add_argument("--reason", default="")

    doctor_p = sub.add_parser("doctor", help="Check SQLite, duplicate commands, example facts and vector backlog.")
    doctor_p.add_argument("--verify-vectors", action="store_true", help="Check every expected document ID in zvec.")
    sync_p = sub.add_parser("sync-vectors", help="Retry pending vector writes without reimporting transcripts.")
    sync_p.add_argument("--repair-missing", action="store_true",
                        help="Audit a compatible index, requeue missing rows, sync and verify.")
    sync_p.add_argument("--dry-run", action="store_true",
                        help="With --repair-missing, report missing counts without writing.")
    sync_p.add_argument("--workspace", default="", help="Restrict to a project and shared global facts.")
    sync_p.add_argument("--max-turns", type=int, default=500, help="Maximum pending turns to examine. Use 0 for all.")

    stat_p = sub.add_parser("status", help="Show SQLite and zvec memory index status.")
    stat_p.add_argument("--workspace", default="")

    prune_p = sub.add_parser("prune", help="Prune stale hook_state and old deleted memories.")
    prune_p.add_argument("--days-hook-state", type=int, default=14)
    prune_p.add_argument("--days-deleted-memories", type=int, default=30)

    inst_p = sub.add_parser("install", help="Configure hooks, MCP, rules, and skills for selected harnesses.")
    inst_p.add_argument(
        "--harness",
        action="append",
        default=[],
        help="Harness to configure (auto, all, antigravity, claude, codex). Repeatable.",
    )
    inst_p.add_argument("--repo-root", default="", help="Override repository root path.")
    inst_p.add_argument("--dry-run", action="store_true")

    uninst_p = sub.add_parser("uninstall", help="Remove one-memory hooks, MCP, and rules from harnesses.")
    uninst_p.add_argument(
        "--harness",
        action="append",
        default=[],
        help="Harness to unconfigure (auto, all, antigravity, claude, codex). Repeatable.",
    )
    uninst_p.add_argument("--repo-root", default="", help="Override repository root path.")
    uninst_p.add_argument("--dry-run", action="store_true")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = MemoryConfig.load(db_override=args.db)

    if args.command == "hook":
        stdin_text = sys.stdin.read()
        out = dispatch_hook(
            args.event,
            stdin_text,
            config,
            harness=args.harness,
            spawn_workers=True,
        )
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0

    if args.command == "mcp":
        serve_stdio(config)
        return 0

    if args.command == "import":
        surfaces = set(args.surface) if args.surface else None
        res = import_all_surfaces(
            config,
            workspace_filter=args.workspace,
            sync_vectors=not args.no_vectors,
            limit=args.limit,
            surfaces=surfaces,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "ingest-session":
        with MemoryStore(config.db_path) as store:
            vstore = None if args.no_vectors else ZvecVectorStore(config)
            res = index_single_session(
                store=store,
                config=config,
                conversation_id=args.conversation_id,
                transcript_path=Path(args.transcript_path).expanduser(),
                workspace_path=args.workspace,
                source_app=args.source_app,
                vector_store=vstore,
                sync_vectors=not args.no_vectors,
            )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "search":
        ws = normalize_workspace_path(args.workspace or "")
        res = hybrid_search(
            config,
            args.query,
            workspace_path=ws,
            scope=args.scope,
            category=args.category,
            limit=args.limit,
            use_vectors=not args.no_vectors,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command in ("handover", "decisions", "task"):
        try:
            with MemoryStore(config.db_path) as store:
                project = Project(store, args.workspace)
                if args.command == "handover":
                    data = project.handover(limit=max(1, min(args.limit, 100)))
                elif args.command == "decisions":
                    data = project.decisions(history=True, memory_id=args.memory_id)
                elif args.status:
                    data = project.update_task(status=args.status, text=args.text, task_id=args.id,
                                               source_app=args.source_app)
                elif args.id or args.text:
                    parser.error("--status is required to set a task")
                else:
                    data = project.tasks()
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0

    if args.command == "save":
        ws = "" if args.scope == "global" else normalize_workspace_path(args.workspace or "")
        with MemoryStore(config.db_path) as store:
            saved = store.save_memory(
                args.content,
                category=args.category,
                scope=args.scope,
                workspace_path=ws,
                source_type="explicit",
                source_app=args.source_app,
                tags=args.tag,
                replaces_id=args.replaces_id,
            )
        if not args.no_vectors:
            vstore = ZvecVectorStore(config)
            if vstore.available():
                written = vstore.upsert_items(
                    [
                        {
                            "id": saved["id"],
                            "text": saved["content"],
                            "doc_kind": "memory",
                            "scope": saved["scope"],
                            "workspace_path": saved["workspace_path"],
                            "repo_root": saved["repo_root"],
                            "category": saved["category"],
                            "source_id": saved["id"],
                        }
                    ]
                )
                if written == 1:
                    if args.replaces_id and args.replaces_id != saved["id"]:
                        vstore.delete_ids([args.replaces_id])
                    with MemoryStore(config.db_path) as store:
                        store.mark_vectors_synced(memory_ids=[saved["id"]])
        print(json.dumps(saved, indent=2, ensure_ascii=False))
        return 0

    if args.command == "forget":
        with MemoryStore(config.db_path) as store:
            res = store.forget_memory(args.memory_id, reason=args.reason)
        vstore = ZvecVectorStore(config)
        if vstore.available():
            vstore.delete_ids([args.memory_id])
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "doctor":
        from .doctor import diagnostics

        report = diagnostics(config, verify_vectors=args.verify_vectors)
        print(json.dumps(report, indent=2))
        return int(
            report.get("sqlite_quick_check") != "ok" or "error" in report
            or any(report.get("missing_vectors", {}).values())
        )

    if args.command == "sync-vectors":
        if args.max_turns < 0:
            parser.error("--max-turns must be nonnegative")
        if not config.db_path.is_file():
            parser.error("Database does not exist")
        vstore = ZvecVectorStore(config)
        if not vstore.available():
            parser.error("Vector indexing is disabled or unavailable")
        if config.zvec_dir.exists() and any(config.zvec_dir.iterdir()) and vstore.needs_rebuild():
            parser.error("Existing index is incompatible. Check the model and index path before rebuilding.")
        if args.dry_run and not args.repair_missing:
            parser.error("--dry-run requires --repair-missing")
        from .doctor import audit_vectors, requeue_missing

        report = {}
        try:
            if args.repair_missing:
                missing = audit_vectors(config, vstore, args.workspace)
                report["missing_before"] = {k: len(v) for k, v in missing.items()}
                if args.dry_run:
                    print(json.dumps({**report, "dry_run": True, "vectors_written": 0}))
                    return 0
            with MemoryStore(config.db_path) as store:
                if args.repair_missing:
                    report["requeued"] = requeue_missing(store.conn, missing)
                report["vectors_written"] = sync_pending_vectors(
                    store, vstore, workspace_path=args.workspace, max_turns=args.max_turns,
                    require_existing=args.repair_missing,
                )
            if args.repair_missing:
                remaining = audit_vectors(config, vstore, args.workspace)
                report["missing_after"] = {k: len(v) for k, v in remaining.items()}
        except (sqlite3.Error, RuntimeError, OSError, ValueError) as exc:
            print(json.dumps({**report, "error": str(exc)}), file=sys.stderr)
            return 1
        print(json.dumps(report))
        return int(any(report.get("missing_after", {}).values()))

    if args.command == "status":
        ws = normalize_workspace_path(args.workspace or "")
        with MemoryStore(config.db_path) as store:
            info = store.stats(ws)
        info["vector"] = ZvecVectorStore(config).status()
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "prune":
        with MemoryStore(config.db_path) as store:
            res = store.prune(
                days_hook_state=args.days_hook_state,
                days_deleted_memories=args.days_deleted_memories,
            )
        print(json.dumps(res, indent=2))
        return 0

    if args.command in ("install", "uninstall"):
        # Keep symlinks in an explicit root: Homebrew passes its stable
        # opt/ path, which must not resolve to the versioned Cellar keg that
        # `brew upgrade` deletes.
        explicit_root = args.repo_root or os.environ.get("ONE_MEMORY_REPO_ROOT", "")
        repo_root = (
            Path(explicit_root).expanduser().absolute()
            if explicit_root
            else Path(__file__).resolve().parents[2]
        )
        harnesses = resolve_harness_selection(args.harness, config)
        res = apply_harness_install(
            repo_root,
            config,
            harnesses,
            install=(args.command == "install"),
            dry_run=bool(args.dry_run),
        )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
