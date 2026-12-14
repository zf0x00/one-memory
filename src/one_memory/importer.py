"""Cross-harness importer and single-session indexer (Antigravity, Claude Code, Codex)."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .config import (
    MemoryConfig,
    find_git_root,
    normalize_workspace_path,
    parse_workspace_uris,
    workspace_family_match,
)
from .db import MemoryStore, utc_now_iso
from .plans import checklist
from .extractor import extract_memories, summarize_session
from .transcript import (
    indexed_chunks,
    infer_brain_dir,
    inspect_transcript_meta,
    parse_transcript,
)
from .vector_store import ZvecVectorStore

_CLAUDE_MEM_TYPE_MAP = {
    "feedback": "preference",
    "user": "preference",
    "project": "architecture",
    "reference": "fact",
}
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)
_UUID_TAIL_RE = re.compile(r"([0-9a-fA-F]{8}-[0-9a-fA-F-]{27,36})$")


def _epoch_to_iso(raw_epoch: Any) -> str:
    try:
        val = float(raw_epoch)
    except (TypeError, ValueError):
        return ""
    if val <= 0:
        return ""
    if val > 1e12:
        val /= 1000.0
    return datetime.fromtimestamp(val, tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _read_conversation_summaries_db(surface_dir: Path) -> dict[str, dict[str, Any]]:
    db_file = surface_dir / "conversation_summaries.db"
    if not db_file.is_file():
        return {}
    rows_map: dict[str, dict[str, Any]] = {}
    try:
        conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, timeout=3.0)
        conn.row_factory = sqlite3.Row
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(conversation_summaries)").fetchall()
        }
        has_parent = "parent_conversation_id" in cols
        has_depth = "nesting_depth" in cols
        select_extra = ""
        if has_parent:
            select_extra += ", parent_conversation_id"
        if has_depth:
            select_extra += ", nesting_depth"

        rows = conn.execute(
            f"""
            SELECT conversation_id, title, preview, step_count, last_modified_time,
                   workspace_uris, last_user_input_time{select_extra}
            FROM conversation_summaries
            """
        ).fetchall()
        for row in rows:
            uris = parse_workspace_uris(row["workspace_uris"])
            rows_map[str(row["conversation_id"])] = {
                "title": str(row["title"] or ""),
                "preview": str(row["preview"] or ""),
                "step_count": int(row["step_count"] or 0),
                "last_modified_time": str(row["last_modified_time"] or ""),
                "workspace_path": uris[0] if uris else "",
                "parent_conversation_id": str(row["parent_conversation_id"] or "") if has_parent else "",
                "nesting_depth": int(row["nesting_depth"] or 0) if has_depth else 0,
            }
        conn.close()
    except sqlite3.Error:
        return {}
    return rows_map


def _infer_workspace_from_files(files_touched: list[str]) -> str:
    for fpath in files_touched:
        if fpath.startswith("/"):
            root = find_git_root(fpath)
            if root:
                return root
    return ""


def _stat_file(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
        return int(st.st_size), int(st.st_mtime_ns)
    except OSError:
        return 0, 0


def _task_mtime(transcript_path: Path) -> int:
    brain = infer_brain_dir(transcript_path)
    return _stat_file(brain / "task.md")[1] if brain else 0


def _is_unchanged_session(existing: Optional[dict[str, Any]], transcript_path: Path, size: int, mtime_ns: int) -> bool:
    if not existing or size <= 0:
        return False
    if existing.get("transcript_path") != str(transcript_path):
        return False
    if int(existing.get("last_indexed_step", -1)) < 0:
        return False
    return (
        int(existing.get("transcript_size", 0)) == size
        and int(existing.get("transcript_mtime_ns", 0)) == mtime_ns
        and int(existing.get("task_mtime_ns", 0)) == _task_mtime(transcript_path)
    )


def _matches_workspace_filter(candidate_ws: str, norm_filter: str, filter_repo: str) -> bool:
    if not norm_filter:
        return True
    norm_cand = normalize_workspace_path(candidate_ws)
    if not norm_cand:
        return False
    cand_repo = find_git_root(norm_cand)
    return workspace_family_match(norm_cand, norm_filter, cand_repo, filter_repo) > 0


def sync_pending_vectors(
    store: MemoryStore,
    vstore: ZvecVectorStore,
    *,
    workspace_path: str = "",
    max_turns: int = 0,
    require_existing: bool = False,
) -> int:
    """Embed and upsert pending memories, sessions (prioritized), and turn chunks into zvec."""
    if not vstore.available():
        return 0
    if vstore.needs_rebuild():
        if require_existing:
            raise RuntimeError("Index changed during repair")
        store.reset_vector_sync_flags()

    def write_batch(items: list[dict[str, Any]]) -> int:
        written = vstore.upsert_items(items, require_existing=True) if require_existing else vstore.upsert_items(items)
        if written != len(items):
            raise RuntimeError(f"Incomplete vector batch ({written}/{len(items)}). Retry sync-vectors.")
        return written

    total_upserted = 0
    # 1. Prioritize all distilled memories and session summaries before bulk turns.
    while True:
        vec_items: list[dict[str, Any]] = []
        synced_mem_ids: list[str] = []
        synced_sess_ids: list[str] = []

        for mem in store.list_unsynced_memories(workspace_path=workspace_path, limit=250):
            vec_items.append(
                {
                    "id": mem["id"],
                    "text": mem["content"],
                    "doc_kind": "memory",
                    "scope": mem["scope"],
                    "workspace_path": mem["workspace_path"],
                    "repo_root": mem["repo_root"],
                    "category": mem["category"],
                    "source_id": mem["id"],
                }
            )
            synced_mem_ids.append(mem["id"])

        for sess in store.list_unsynced_sessions(workspace_path=workspace_path, limit=200):
            cid = sess["conversation_id"]
            vec_items.append(
                {
                    "id": f"sess:{cid}",
                    "text": f"{sess['title']}\n{sess['summary']}",
                    "doc_kind": "session",
                    "scope": "workspace" if sess["workspace_path"] else "global",
                    "workspace_path": sess["workspace_path"],
                    "repo_root": sess["repo_root"],
                    "category": "session",
                    "source_id": cid,
                }
            )
            synced_sess_ids.append(cid)

        if not synced_mem_ids and not synced_sess_ids:
            break
        if vec_items:
            total_upserted += write_batch(vec_items)
        store.mark_vectors_synced(
            memory_ids=synced_mem_ids,
            session_ids=synced_sess_ids,
        )

    # 2. Embed recent conversational turns (optionally bounded on bulk historical imports).
    turns_processed = 0
    while True:
        batch_limit = 100 if max_turns <= 0 else min(100, max_turns - turns_processed)
        if batch_limit <= 0:
            break
        turn_items: list[dict[str, Any]] = []
        synced_turn_pairs: list[tuple[str, int]] = []
        for turn in store.list_unsynced_turns(workspace_path=workspace_path, limit=batch_limit):
            cid = turn["conversation_id"]
            step_idx = int(turn["step_index"])
            synced_turn_pairs.append((cid, step_idx))
            turns_processed += 1
            text = str(turn["content"] or "")
            if len(text) < 40 or text.startswith("Tool actions on:"):
                continue
            for c_idx, chunk in enumerate(indexed_chunks(text)):
                turn_items.append(
                    {
                        "id": f"turn:{cid}:{step_idx}:{c_idx}",
                        "text": chunk,
                        "doc_kind": "turn",
                        "scope": "workspace" if turn["workspace_path"] else "global",
                        "workspace_path": turn["workspace_path"],
                        "repo_root": turn["repo_root"],
                        "category": turn["role"],
                        "source_id": cid,
                    }
                )

        if not synced_turn_pairs:
            break
        if turn_items:
            total_upserted += write_batch(turn_items)
        store.mark_vectors_synced(turn_pairs=synced_turn_pairs)

    return total_upserted


def index_single_session(
    *,
    store: MemoryStore,
    config: MemoryConfig,
    conversation_id: str,
    transcript_path: Path,
    workspace_path: str = "",
    source_app: str = "antigravity",
    title: str = "",
    preview: str = "",
    last_modified_at: str = "",
    parent_conversation_id: str = "",
    nesting_depth: int = 0,
    vector_store: Optional[ZvecVectorStore] = None,
    sync_vectors: bool = True,
) -> dict[str, Any]:
    """Incrementally index one transcript (Antigravity, Claude Code, or Codex) into SQLite + zvec."""
    norm_ws = normalize_workspace_path(workspace_path)
    existing = store.get_session(conversation_id)
    file_size, file_mtime_ns = _stat_file(transcript_path)
    if _is_unchanged_session(existing, transcript_path, file_size, file_mtime_ns):
        return {"conversation_id": conversation_id, "updated": False, "new_turns": 0, "new_memories": 0}

    after_step = int(existing["last_indexed_step"]) if existing else -1
    parsed = parse_transcript(
        transcript_path,
        after_step_index=after_step,
        workspace_path=norm_ws,
        source_app=source_app,
    )
    if parsed.is_external_import:
        return {"conversation_id": conversation_id, "updated": False, "new_turns": 0, "new_memories": 0}

    if not norm_ws and parsed.workspace_path:
        norm_ws = parsed.workspace_path
    if not norm_ws and parsed.files_touched:
        norm_ws = _infer_workspace_from_files(parsed.files_touched)

    task_mtime = _task_mtime(transcript_path)
    if (not parsed.turns and existing and existing["step_count"] >= parsed.step_count
            and existing["task_mtime_ns"] == task_mtime and parsed.plan is None):
        return {"conversation_id": conversation_id, "updated": False, "new_turns": 0, "new_memories": 0}

    full_parsed = (
        parsed
        if after_step < 0
        else parse_transcript(
            transcript_path,
            after_step_index=-1,
            workspace_path=norm_ws,
            source_app=source_app,
        )
    )
    if not norm_ws and full_parsed.workspace_path:
        norm_ws = full_parsed.workspace_path

    eff_parent = parent_conversation_id or full_parsed.parent_conversation_id
    eff_depth = int(nesting_depth)
    if eff_depth == 0 and (full_parsed.is_subagent or eff_parent):
        eff_depth = 1

    brain_dir = infer_brain_dir(transcript_path)
    task_plan = checklist(brain_dir) if brain_dir else full_parsed.plan
    plan_at = _epoch_to_iso(task_mtime / 1e9) if task_mtime else full_parsed.plan_at
    summary_info = summarize_session(
        full_parsed.turns,
        full_parsed.files_touched,
        brain_dir=brain_dir,
        existing_title=title or full_parsed.title or (existing["title"] if existing else ""),
        existing_preview=preview,
        existing_open_tasks=full_parsed.open_tasks,
        task_plan=task_plan,
    )

    inserted_turns = store.insert_turns(conversation_id, norm_ws, parsed.turns)
    effective_modified = (
        last_modified_at
        or parsed.last_modified_at
        or (existing["last_modified_at"] if existing else "")
        or (_epoch_to_iso(file_mtime_ns / 1e9) if file_mtime_ns else "")
        or utc_now_iso()
    )
    store.upsert_session(
        conversation_id=conversation_id,
        source_app=source_app,
        workspace_path=norm_ws,
        title=summary_info["title"],
        summary=summary_info["summary"],
        user_goal=summary_info["user_goal"],
        key_outcomes=summary_info["key_outcomes"],
        files_touched=full_parsed.files_touched,
        transcript_path=str(transcript_path),
        step_count=max(full_parsed.step_count, parsed.step_count),
        last_indexed_step=max(parsed.max_step_index, after_step),
        last_modified_at=effective_modified,
        created_at=full_parsed.created_at or effective_modified,
        parent_conversation_id=eff_parent,
        nesting_depth=eff_depth,
        open_tasks=summary_info.get("open_tasks", ""),
        plan=task_plan,
        plan_at=plan_at,
        task_mtime_ns=task_mtime,
        transcript_size=file_size,
        transcript_mtime_ns=file_mtime_ns,
    )

    saved_memories: list[dict[str, Any]] = []
    if norm_ws and eff_depth == 0 and not eff_parent:
        extracted = extract_memories(
            parsed.turns,
            max_items=config.max_auto_memories_per_session,
            brain_dir=brain_dir,
            tool_commands=full_parsed.tool_commands,
            workspace_path=norm_ws,
            llm_provider=config.llm_provider,
            llm_model=config.llm_model,
            llm_url=config.llm_url,
        )
        for cand in extracted:
            mem = store.save_memory(
                cand["content"],
                category=cand["category"],
                scope="workspace",
                workspace_path=norm_ws,
                source_conversation_id=conversation_id,
                source_type="auto_stop",
                source_app=source_app,
                confidence=cand["confidence"],
            )
            if not mem.get("deduplicated"):
                saved_memories.append(mem)

    vector_count = 0
    if sync_vectors and vector_store:
        vector_count = sync_pending_vectors(store, vector_store, workspace_path=norm_ws)

    return {
        "conversation_id": conversation_id,
        "workspace_path": norm_ws,
        "updated": True,
        "new_turns": inserted_turns,
        "new_memories": len(saved_memories),
        "vector_items": vector_count,
    }


def _parse_claude_memory_markdown(md_path: Path) -> Optional[dict[str, Any]]:
    try:
        raw = md_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not raw:
        return None

    name = md_path.stem.replace("-", " ")
    description = ""
    mem_type = "project"
    body = raw

    match = _FRONTMATTER_RE.match(raw)
    if match:
        fm_block, body = match.group(1), match.group(2).strip()
        for line in fm_block.splitlines():
            stripped = line.strip()
            if stripped.startswith("name:"):
                name = stripped.split(":", 1)[1].strip().strip("\"'") or name
            elif stripped.startswith("description:"):
                description = stripped.split(":", 1)[1].strip().strip("\"'")
            elif stripped.startswith("type:"):
                mem_type = stripped.split(":", 1)[1].strip().strip("\"'").lower()

    clean_body = re.sub(r"\s+", " ", re.sub(r"^\*\*[^*]+:\*\*\s*", "", body)).strip()
    if description and clean_body and description.lower() not in clean_body.lower():
        content = f"{name}: {description} — {clean_body[:220]}"
    elif description:
        content = f"{name}: {description}"
    elif clean_body:
        content = f"{name}: {clean_body[:280]}"
    else:
        return None

    if len(content) > 360:
        content = content[:357].rstrip() + "..."
    category = _CLAUDE_MEM_TYPE_MAP.get(mem_type, "fact")
    return {
        "content": content,
        "category": category,
        "tags": [md_path.stem, mem_type] if mem_type else [md_path.stem],
    }


def _import_claude_memory_dir(
    store: MemoryStore,
    project_dir: Path,
    workspace_path: str,
) -> int:
    mem_dir = project_dir / "memory"
    if not mem_dir.is_dir() or not workspace_path:
        return 0
    md_files = sorted(mem_dir.glob("*.md"))
    if not md_files:
        return 0
    topic_files = [f for f in md_files if f.name != "MEMORY.md"]
    if not topic_files:
        return 0

    added = 0
    for md_path in topic_files:
        _, mtime_ns = _stat_file(md_path)
        meta_key = f"claude_md_mtime:{project_dir.name}/{md_path.name}"
        if store.get_meta(meta_key) == str(mtime_ns) and mtime_ns > 0:
            continue

        parsed = _parse_claude_memory_markdown(md_path)
        if not parsed:
            continue
        source_cid = f"claude-mem:{project_dir.name}:{md_path.stem}"
        prev_row = store.conn.execute(
            "SELECT id FROM memories WHERE source_conversation_id = ? AND status = 'active' LIMIT 1",
            (source_cid,),
        ).fetchone()
        replaces_id = str(prev_row["id"]) if prev_row else ""

        saved = store.save_memory(
            parsed["content"],
            category=parsed["category"],
            scope="workspace",
            workspace_path=workspace_path,
            source_conversation_id=source_cid,
            source_type="claude_md",
            source_app="claude-code",
            tags=parsed["tags"],
            confidence=0.88,
            replaces_id=replaces_id,
            updated_at=_epoch_to_iso(mtime_ns / 1e9) if mtime_ns > 0 else "",
        )
        if not saved.get("deduplicated"):
            added += 1
        if mtime_ns > 0:
            store.set_meta(meta_key, str(mtime_ns))
    return added


def _import_claude_projects(
    store: MemoryStore,
    config: MemoryConfig,
    *,
    norm_filter: str = "",
    filter_repo: str = "",
    limit: int = 0,
    already_count: int = 0,
) -> tuple[int, int, int]:
    projects_dir = config.claude_projects_dir()
    if not projects_dir:
        return 0, 0, 0

    sessions_indexed = 0
    turns_added = 0
    memories_added = 0
    slug_to_ws: dict[str, str] = {}

    project_dirs = sorted(
        [p for p in projects_dir.iterdir() if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    for proj_dir in project_dirs:
        jsonl_files = sorted(
            proj_dir.glob("*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for tfile in jsonl_files:
            if limit and (already_count + sessions_indexed) >= limit:
                break
            conv_id = tfile.stem
            existing = store.get_session(conv_id)
            fsize, fmtime_ns = _stat_file(tfile)
            if _is_unchanged_session(existing, tfile, fsize, fmtime_ns):
                if existing and existing.get("workspace_path") and proj_dir.name not in slug_to_ws:
                    slug_to_ws[proj_dir.name] = existing["workspace_path"]
                continue

            head = inspect_transcript_meta(tfile)
            ws_path = head.get("workspace_path") or (existing["workspace_path"] if existing else "") or slug_to_ws.get(proj_dir.name, "")
            if ws_path and proj_dir.name not in slug_to_ws:
                slug_to_ws[proj_dir.name] = ws_path
            if norm_filter and not _matches_workspace_filter(ws_path, norm_filter, filter_repo):
                continue

            res = index_single_session(
                store=store,
                config=config,
                conversation_id=conv_id,
                transcript_path=tfile,
                workspace_path=ws_path,
                source_app="claude-code",
                title=head.get("title", ""),
                parent_conversation_id="",
                nesting_depth=1 if head.get("is_subagent") else 0,
                vector_store=None,
                sync_vectors=False,
            )
            if res["updated"]:
                sessions_indexed += 1
                turns_added += res["new_turns"]
                memories_added += res["new_memories"]
                if res.get("workspace_path") and proj_dir.name not in slug_to_ws:
                    slug_to_ws[proj_dir.name] = res["workspace_path"]

        ws_for_mem = slug_to_ws.get(proj_dir.name, "")
        if not ws_for_mem and jsonl_files:
            ws_for_mem = inspect_transcript_meta(jsonl_files[0]).get("workspace_path", "")
        if ws_for_mem and (not norm_filter or _matches_workspace_filter(ws_for_mem, norm_filter, filter_repo)):
            memories_added += _import_claude_memory_dir(store, proj_dir, ws_for_mem)

        if limit and (already_count + sessions_indexed) >= limit:
            break

    return sessions_indexed, turns_added, memories_added


def _load_codex_imported_ids(codex_home: Path) -> set[str]:
    imp_file = codex_home / "external_agent_session_imports.json"
    if not imp_file.is_file():
        return set()
    try:
        loaded = json.loads(imp_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    ids: set[str] = set()
    for rec in loaded.get("records", []) if isinstance(loaded, dict) else []:
        if isinstance(rec, dict) and rec.get("imported_thread_id"):
            ids.add(str(rec["imported_thread_id"]))
    return ids


def _read_codex_state_db(codex_home: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    db_file = codex_home / "state_5.sqlite"
    if not db_file.is_file():
        return {}, {}
    threads: dict[str, dict[str, Any]] = {}
    spawn_parents: dict[str, str] = {}
    try:
        conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, timeout=3.0)
        conn.row_factory = sqlite3.Row
        try:
            for row in conn.execute("SELECT parent_thread_id, child_thread_id FROM thread_spawn_edges").fetchall():
                spawn_parents[str(row["child_thread_id"])] = str(row["parent_thread_id"])
        except sqlite3.Error:
            pass
        for row in conn.execute(
            "SELECT id, rollout_path, created_at, updated_at, source, cwd, title FROM threads ORDER BY updated_at DESC"
        ).fetchall():
            threads[str(row["id"])] = {
                "rollout_path": str(row["rollout_path"] or ""),
                "created_at": _epoch_to_iso(row["created_at"]),
                "updated_at": _epoch_to_iso(row["updated_at"]),
                "source": str(row["source"] or ""),
                "cwd": str(row["cwd"] or ""),
                "title": str(row["title"] or ""),
            }
        conn.close()
    except sqlite3.Error:
        return {}, {}
    return threads, spawn_parents


def _resolve_codex_rollout_file(raw_path: str) -> Optional[Path]:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_file():
        return p
    zst_p = Path(str(p) + ".zst")
    if zst_p.is_file():
        return zst_p
    return None


def _extract_codex_id_from_filename(path: Path) -> str:
    stem = path.name
    if stem.endswith(".jsonl.zst"):
        stem = stem[:-10]
    elif stem.endswith(".jsonl"):
        stem = stem[:-6]
    match = _UUID_TAIL_RE.search(stem)
    return match.group(1) if match else stem


def _import_codex_sessions(
    store: MemoryStore,
    config: MemoryConfig,
    *,
    norm_filter: str = "",
    filter_repo: str = "",
    limit: int = 0,
    already_count: int = 0,
) -> tuple[int, int, int]:
    codex_home = config.codex_home
    sessions_dir = config.codex_sessions_dir()
    db_file = codex_home / "state_5.sqlite"
    if not sessions_dir and not db_file.is_file():
        return 0, 0, 0

    imported_ids = _load_codex_imported_ids(codex_home)
    thread_meta, spawn_parents = _read_codex_state_db(codex_home)

    candidates: dict[str, tuple[Path, dict[str, Any]]] = {}
    for tid, meta in thread_meta.items():
        if tid in imported_ids:
            continue
        resolved = _resolve_codex_rollout_file(meta.get("rollout_path", ""))
        if resolved:
            candidates[tid] = (resolved, meta)

    if sessions_dir:
        for root, _, filenames in os.walk(sessions_dir):
            for fname in filenames:
                if not (fname.endswith(".jsonl") or fname.endswith(".jsonl.zst")):
                    continue
                fpath = Path(root) / fname
                tid = _extract_codex_id_from_filename(fpath)
                if tid in imported_ids or tid in candidates:
                    continue
                candidates[tid] = (fpath, thread_meta.get(tid, {}))

    # Order newest files first
    ordered = sorted(
        candidates.items(),
        key=lambda item: _stat_file(item[1][0])[1],
        reverse=True,
    )

    sessions_indexed = 0
    turns_added = 0
    memories_added = 0

    for tid, (rfile, meta) in ordered:
        if limit and (already_count + sessions_indexed) >= limit:
            break
        existing = store.get_session(tid)
        fsize, fmtime_ns = _stat_file(rfile)
        if _is_unchanged_session(existing, rfile, fsize, fmtime_ns):
            continue

        ws_path = meta.get("cwd", "")
        if not ws_path:
            head = inspect_transcript_meta(rfile)
            if head.get("is_external_import"):
                continue
            ws_path = head.get("workspace_path", "")
        if norm_filter and not _matches_workspace_filter(ws_path, norm_filter, filter_repo):
            continue

        parent_tid = spawn_parents.get(tid, "")
        res = index_single_session(
            store=store,
            config=config,
            conversation_id=tid,
            transcript_path=rfile,
            workspace_path=ws_path,
            source_app="codex",
            title=meta.get("title", ""),
            last_modified_at=meta.get("updated_at", ""),
            parent_conversation_id=parent_tid,
            nesting_depth=1 if parent_tid else 0,
            vector_store=None,
            sync_vectors=False,
        )
        if res["updated"]:
            sessions_indexed += 1
            turns_added += res["new_turns"]
            memories_added += res["new_memories"]

    return sessions_indexed, turns_added, memories_added


def import_all_surfaces(
    config: MemoryConfig,
    *,
    workspace_filter: str = "",
    sync_vectors: bool = True,
    limit: int = 0,
    surfaces: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Import existing Antigravity, Claude Code, and Codex sessions into memory.sqlite and zvec."""
    norm_filter = normalize_workspace_path(workspace_filter)
    filter_repo = find_git_root(norm_filter) if norm_filter else ""
    wanted = {s.lower() for s in surfaces} if surfaces else {"antigravity", "claude-code", "codex"}

    sessions_indexed = 0
    turns_added = 0
    memories_added = 0
    vectors_added = 0

    with MemoryStore(config.db_path) as store:
        vstore = ZvecVectorStore(config) if sync_vectors else None

        if "antigravity" in wanted:
            for surface_name, surface_dir in config.surface_dirs():
                meta_map = _read_conversation_summaries_db(surface_dir)
                brain_dir = surface_dir / "brain"
                candidates: dict[str, Path] = {}
                if brain_dir.is_dir():
                    for tfile in sorted(
                        brain_dir.glob("*/.system_generated/logs/transcript.jsonl"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    ):
                        conv_id = tfile.parent.parent.parent.name
                        candidates[conv_id] = tfile

                for conv_id, tfile in candidates.items():
                    if limit and sessions_indexed >= limit:
                        break
                    meta = meta_map.get(conv_id, {})
                    ws_path = meta.get("workspace_path", "")
                    if norm_filter and ws_path and not _matches_workspace_filter(ws_path, norm_filter, filter_repo):
                        continue

                    res = index_single_session(
                        store=store,
                        config=config,
                        conversation_id=conv_id,
                        transcript_path=tfile,
                        workspace_path=ws_path,
                        source_app=surface_name,
                        title=meta.get("title", ""),
                        preview=meta.get("preview", ""),
                        last_modified_at=meta.get("last_modified_time", ""),
                        parent_conversation_id=meta.get("parent_conversation_id", ""),
                        nesting_depth=int(meta.get("nesting_depth", 0)),
                        vector_store=None,
                        sync_vectors=False,
                    )
                    if res["updated"]:
                        sessions_indexed += 1
                        turns_added += res["new_turns"]
                        memories_added += res["new_memories"]

                for conv_id, meta in meta_map.items():
                    ws_path = meta.get("workspace_path", "")
                    if norm_filter and ws_path and not _matches_workspace_filter(ws_path, norm_filter, filter_repo):
                        continue
                    if conv_id in candidates or store.get_session(conv_id):
                        continue
                    if limit and sessions_indexed >= limit:
                        break
                    if meta.get("title") or meta.get("preview"):
                        store.upsert_session(
                            conversation_id=conv_id,
                            source_app=surface_name,
                            workspace_path=ws_path,
                            title=meta.get("title", ""),
                            summary=meta.get("preview", ""),
                            user_goal=meta.get("preview", ""),
                            key_outcomes="",
                            files_touched=[],
                            transcript_path="",
                            step_count=meta.get("step_count", 0),
                            last_indexed_step=-1,
                            last_modified_at=meta.get("last_modified_time", ""),
                            created_at=meta.get("last_modified_time", ""),
                            parent_conversation_id=meta.get("parent_conversation_id", ""),
                            nesting_depth=int(meta.get("nesting_depth", 0)),
                        )
                        sessions_indexed += 1

        if "claude-code" in wanted and (not limit or sessions_indexed < limit):
            c_sess, c_turns, c_mem = _import_claude_projects(
                store,
                config,
                norm_filter=norm_filter,
                filter_repo=filter_repo,
                limit=limit,
                already_count=sessions_indexed,
            )
            sessions_indexed += c_sess
            turns_added += c_turns
            memories_added += c_mem

        if "codex" in wanted and (not limit or sessions_indexed < limit):
            x_sess, x_turns, x_mem = _import_codex_sessions(
                store,
                config,
                norm_filter=norm_filter,
                filter_repo=filter_repo,
                limit=limit,
                already_count=sessions_indexed,
            )
            sessions_indexed += x_sess
            turns_added += x_turns
            memories_added += x_mem

        if sync_vectors and vstore:
            bulk_turn_cap = int(
                os.environ.get("ONE_MEMORY_BULK_TURN_VECTORS")
                or os.environ.get("ANTIGRAVITY_MEMORY_BULK_TURN_VECTORS")
                or 2000
            )
            vectors_added = sync_pending_vectors(
                store,
                vstore,
                workspace_path=norm_filter,
                max_turns=bulk_turn_cap,
            )

        imported_at = utc_now_iso()
        store.set_meta("last_import_at", imported_at)
        if not limit and not surfaces and (sync_vectors or not config.enable_vectors):
            key = f"workspace_import:{norm_filter}" if norm_filter else "full_import_at"
            store.set_meta(key, imported_at)

    return {
        "sessions_indexed": sessions_indexed,
        "turns_added": turns_added,
        "memories_added": memories_added,
        "vectors_added": vectors_added,
    }


def refresh_workspace_harness_sessions(
    store: MemoryStore,
    config: MemoryConfig,
    workspace_path: str,
    exclude_conversation_id: str = "",
) -> tuple[bool, bool]:
    """Quickly refresh modified or newly created workspace sessions across all harnesses.

    Returns:
        (any_updated, should_spawn_background_import)
    """
    if not workspace_path:
        return False, False
    norm_ws = normalize_workspace_path(workspace_path)
    repo_root = find_git_root(norm_ws)
    refreshed = False
    needs_bg = False

    # 1. Refresh up to 3 most-recent indexed sibling sessions if modified on disk
    for sess in store.list_recent_sessions(
        workspace_path=norm_ws,
        exclude_conversation_id=exclude_conversation_id,
        limit=3,
    ):
        tpath_raw = sess.get("transcript_path") or ""
        if not tpath_raw:
            continue
        tpath = Path(tpath_raw)
        if not tpath.is_file():
            continue
        fsize, fmtime_ns = _stat_file(tpath)
        if _is_unchanged_session(sess, tpath, fsize, fmtime_ns):
            continue
        res = index_single_session(
            store=store,
            config=config,
            conversation_id=sess["conversation_id"],
            transcript_path=tpath,
            workspace_path=sess["workspace_path"],
            source_app=sess.get("source_app", "antigravity"),
            title=sess.get("title", ""),
            parent_conversation_id=sess.get("parent_conversation_id", ""),
            nesting_depth=int(sess.get("nesting_depth", 0)),
            vector_store=None,
            sync_vectors=False,
        )
        if res.get("updated"):
            refreshed = True

    # 2. Fast-check Codex state_5.sqlite for up to 2 recent unindexed sessions in this repo
    codex_threads, spawn_parents = _read_codex_state_db(config.codex_home)
    if codex_threads:
        imported_ids = _load_codex_imported_ids(config.codex_home)
        checked = 0
        for tid, meta in codex_threads.items():
            if tid == exclude_conversation_id or tid in imported_ids or tid in spawn_parents:
                continue
            if not _matches_workspace_filter(meta.get("cwd", ""), norm_ws, repo_root):
                continue
            checked += 1
            if checked > 2:
                break
            rfile = _resolve_codex_rollout_file(meta.get("rollout_path", ""))
            if not rfile:
                continue
            existing = store.get_session(tid)
            fsize, fmtime_ns = _stat_file(rfile)
            if _is_unchanged_session(existing, rfile, fsize, fmtime_ns):
                continue
            if fsize <= 512_000 and rfile.suffix == ".jsonl":
                res = index_single_session(
                    store=store,
                    config=config,
                    conversation_id=tid,
                    transcript_path=rfile,
                    workspace_path=meta.get("cwd", norm_ws),
                    source_app="codex",
                    title=meta.get("title", ""),
                    last_modified_at=meta.get("updated_at", ""),
                    vector_store=None,
                    sync_vectors=False,
                )
                if res.get("updated"):
                    refreshed = True
            else:
                needs_bg = True

    # 3. Fast-check Claude Code matching project folder(s) by slug prefix
    projects_dir = config.claude_projects_dir()
    if projects_dir:
        base_target = repo_root or norm_ws
        slug_prefix = re.sub(r"[^A-Za-z0-9]", "-", base_target)
        for pdir in projects_dir.iterdir():
            if not pdir.is_dir():
                continue
            if not (pdir.name == slug_prefix or pdir.name.startswith(slug_prefix + "--")):
                continue
            for tfile in sorted(pdir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:2]:
                conv_id = tfile.stem
                if conv_id == exclude_conversation_id:
                    continue
                existing = store.get_session(conv_id)
                fsize, fmtime_ns = _stat_file(tfile)
                if _is_unchanged_session(existing, tfile, fsize, fmtime_ns):
                    continue
                if fsize <= 512_000:
                    head = inspect_transcript_meta(tfile)
                    head_ws = head.get("workspace_path") or ""
                    if head_ws and not _matches_workspace_filter(head_ws, norm_ws, repo_root):
                        continue
                    res = index_single_session(
                        store=store,
                        config=config,
                        conversation_id=conv_id,
                        transcript_path=tfile,
                        workspace_path=head_ws or norm_ws,
                        source_app="claude-code",
                        title=head.get("title", ""),
                        nesting_depth=1 if head.get("is_subagent") else 0,
                        vector_store=None,
                        sync_vectors=False,
                    )
                    if res.get("updated"):
                        refreshed = True
                else:
                    needs_bg = True

    return refreshed, needs_bg


def resolve_codex_rollout_for_session(config: MemoryConfig, session_id: str) -> Optional[Path]:
    """Locate a Codex rollout file by session_id when Stop hook omits transcript_path."""
    if not session_id:
        return None
    thread_meta, _ = _read_codex_state_db(config.codex_home)
    meta = thread_meta.get(session_id)
    if meta:
        resolved = _resolve_codex_rollout_file(meta.get("rollout_path", ""))
        if resolved:
            return resolved
    sessions_dir = config.codex_sessions_dir()
    if sessions_dir:
        for root, _, filenames in os.walk(sessions_dir):
            for fname in filenames:
                if session_id in fname and (fname.endswith(".jsonl") or fname.endswith(".jsonl.zst")):
                    return Path(root) / fname
    return None


def read_direct_fallback_sessions(
    config: MemoryConfig,
    workspace_path: str,
    exclude_conversation_id: str = "",
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Fast direct fallback read across Antigravity, Codex, and Claude Code on cold first start."""
    norm_ws = normalize_workspace_path(workspace_path)
    if not norm_ws:
        return []
    repo_root = find_git_root(norm_ws)
    found: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for surface_name, surface_dir in config.surface_dirs():
        meta_map = _read_conversation_summaries_db(surface_dir)
        for conv_id, meta in meta_map.items():
            if conv_id == exclude_conversation_id or conv_id in seen_ids:
                continue
            if meta.get("parent_conversation_id") or int(meta.get("nesting_depth", 0)) > 0:
                continue
            ws = normalize_workspace_path(meta.get("workspace_path", ""))
            if not _matches_workspace_filter(ws, norm_ws, repo_root):
                continue
            seen_ids.add(conv_id)
            found.append(
                {
                    "conversation_id": conv_id,
                    "source_app": surface_name,
                    "workspace_path": ws,
                    "title": meta.get("title", ""),
                    "user_goal": meta.get("preview", ""),
                    "key_outcomes": "",
                    "files_touched": [],
                    "last_modified_at": meta.get("last_modified_time", ""),
                }
            )

    codex_threads, spawn_parents = _read_codex_state_db(config.codex_home)
    imported_ids = _load_codex_imported_ids(config.codex_home) if codex_threads else set()
    for tid, meta in codex_threads.items():
        if tid == exclude_conversation_id or tid in seen_ids or tid in imported_ids or tid in spawn_parents:
            continue
        ws = normalize_workspace_path(meta.get("cwd", ""))
        if not _matches_workspace_filter(ws, norm_ws, repo_root):
            continue
        seen_ids.add(tid)
        found.append(
            {
                "conversation_id": tid,
                "source_app": "codex",
                "workspace_path": ws,
                "title": meta.get("title", ""),
                "user_goal": "",
                "key_outcomes": "",
                "files_touched": [],
                "last_modified_at": meta.get("updated_at", ""),
            }
        )

    projects_dir = config.claude_projects_dir()
    if projects_dir:
        base_target = repo_root or norm_ws
        slug_prefix = re.sub(r"[^A-Za-z0-9]", "-", base_target)
        for pdir in projects_dir.iterdir():
            if not pdir.is_dir():
                continue
            if not (pdir.name == slug_prefix or pdir.name.startswith(slug_prefix + "--")):
                continue
            for tfile in sorted(pdir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
                conv_id = tfile.stem
                if conv_id == exclude_conversation_id or conv_id in seen_ids:
                    continue
                head = inspect_transcript_meta(tfile)
                ws = normalize_workspace_path(head.get("workspace_path", ""))
                if not _matches_workspace_filter(ws, norm_ws, repo_root):
                    continue
                seen_ids.add(conv_id)
                found.append(
                    {
                        "conversation_id": conv_id,
                        "source_app": "claude-code",
                        "workspace_path": ws,
                        "title": head.get("title", "") or conv_id[:8],
                        "user_goal": "",
                        "key_outcomes": "",
                        "files_touched": [],
                        "last_modified_at": head.get("created_at", "") or _epoch_to_iso(_stat_file(tfile)[1] / 1e9),
                    }
                )

    found.sort(key=lambda item: item["last_modified_at"], reverse=True)
    return found[:limit]
