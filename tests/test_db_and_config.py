"""Tests for config normalization and SQLite FTS5 MemoryStore."""

from __future__ import annotations

from pathlib import Path

from one_memory.config import (
    MemoryConfig,
    find_git_root,
    normalize_workspace_path,
    parse_workspace_uris,
)
from one_memory.db import MemoryStore, build_fts_query, recency_boost


def test_path_and_uri_normalization(tmp_path: Path) -> None:
    spaced = tmp_path / "my app"
    spaced.mkdir()
    assert normalize_workspace_path(f"file://{spaced}/") == normalize_workspace_path(str(spaced))
    assert normalize_workspace_path("file:///Users/demo/my%20repo/") == "/Users/demo/my repo"
    assert parse_workspace_uris(f'["file://{spaced}/", "file://{spaced}"]') == [
        normalize_workspace_path(str(spaced))
    ]


def test_find_git_root(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sub = repo / "packages" / "web"
    (repo / ".git").mkdir(parents=True)
    sub.mkdir(parents=True)
    assert find_git_root(str(sub)) == normalize_workspace_path(str(repo))


def test_fts_query_sanitization() -> None:
    assert build_fts_query('how does C++ "auth-token.py" OR NOT work?') == (
        '"auth" AND "token" AND "py" AND "work"'
    )
    assert build_fts_query("how can we use this?") == ""
    assert build_fts_query("???!!!") == ""


def test_memory_save_dedup_supersede_and_forget(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.sqlite"
    ws = str(tmp_path / "proj")
    Path(ws).mkdir()

    with MemoryStore(db_path) as store:
        m1 = store.save_memory(
            "Always run pytest before committing.",
            category="convention",
            scope="workspace",
            workspace_path=ws,
            tags=["testing"],
        )
        assert not m1["deduplicated"]

        m1_dup = store.save_memory(
            "  always run   pytest before committing. ",
            category="convention",
            scope="workspace",
            workspace_path=ws,
            tags=["ci"],
        )
        assert m1_dup["deduplicated"]
        assert m1_dup["id"] == m1["id"]
        assert sorted(m1_dup["tags"]) == ["ci", "testing"]

        m2 = store.save_memory(
            "Run uv run pytest -q before committing.",
            category="convention",
            scope="workspace",
            workspace_path=ws,
            replaces_id=m1["id"],
        )
        active = store.list_memories(workspace_path=ws, scope="workspace")
        assert [m["id"] for m in active] == [m2["id"]]

        hits = store.search("pytest -q", workspace_path=ws)
        assert [m["id"] for m in hits["memories"]] == [m2["id"]]

        res = store.forget_memory(m2["id"], reason="obsolete")
        assert res["deleted"] is True
        assert store.list_memories(workspace_path=ws, scope="workspace") == []
        assert store.search("pytest", workspace_path=ws)["memories"] == []


def test_workspace_isolation_and_global_scope(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.sqlite"
    ws_a = str(tmp_path / "repo_a")
    ws_b = str(tmp_path / "repo_b")
    Path(ws_a).mkdir()
    Path(ws_b).mkdir()

    with MemoryStore(db_path) as store:
        store.save_memory("Repo A uses PostgreSQL.", workspace_path=ws_a, scope="workspace")
        store.save_memory("Repo B uses DynamoDB.", workspace_path=ws_b, scope="workspace")
        store.save_memory("User prefers concise diffs.", scope="global")

        a_items = store.list_memories(workspace_path=ws_a, scope="all")
        contents = [m["content"] for m in a_items]
        assert "Repo A uses PostgreSQL." in contents
        assert "User prefers concise diffs." in contents
        assert "Repo B uses DynamoDB." not in contents


def test_parent_home_dir_does_not_bleed_into_child_project(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.sqlite"
    home_like = tmp_path
    child_proj = tmp_path / "apps" / "my_app"
    child_proj.mkdir(parents=True)

    with MemoryStore(db_path) as store:
        store.save_memory("Random chat in home folder.", workspace_path=str(home_like), scope="workspace")
        store.upsert_session(
            conversation_id="home-conv",
            source_app="antigravity-cli",
            workspace_path=str(home_like),
            title="Home session",
            summary="Should stay isolated",
            user_goal="",
            key_outcomes="",
            files_touched=[],
            transcript_path="",
            step_count=1,
            last_indexed_step=0,
            last_modified_at="2026-12-06T00:00:00Z",
            created_at="2026-12-06T00:00:00Z",
        )
        assert store.list_memories(workspace_path=str(child_proj), scope="workspace") == []
        assert store.list_recent_sessions(workspace_path=str(child_proj)) == []


def test_config_load_respects_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ONE_MEMORY_GEMINI_HOME", str(tmp_path / ".gemini"))
    monkeypatch.setenv("ONE_MEMORY_ENABLE_VECTORS", "false")
    monkeypatch.setenv("ONE_MEMORY_EMBED_DIM", "384")
    monkeypatch.setenv("ONE_MEMORY_ORT_PROVIDERS", "CoreMLExecutionProvider,CPUExecutionProvider")
    cfg = MemoryConfig.load()
    assert cfg.db_path == tmp_path / ".gemini" / "memory" / "memory.sqlite"
    assert cfg.enable_vectors is False
    assert cfg.embed_dim == 384
    assert cfg.ort_providers == ("CoreMLExecutionProvider", "CPUExecutionProvider")

    # Legacy ANTIGRAVITY_MEMORY_* variables remain supported as fallback
    monkeypatch.delenv("ONE_MEMORY_GEMINI_HOME")
    monkeypatch.delenv("ONE_MEMORY_ENABLE_VECTORS")
    monkeypatch.setenv("ANTIGRAVITY_GEMINI_HOME", str(tmp_path / ".legacy_gemini"))
    monkeypatch.setenv("ANTIGRAVITY_MEMORY_ENABLE_VECTORS", "false")
    legacy_cfg = MemoryConfig.load()
    assert legacy_cfg.db_path == tmp_path / ".legacy_gemini" / "memory" / "memory.sqlite"
    assert legacy_cfg.enable_vectors is False


def test_identifier_expansion_recency_and_subagent_filtering(tmp_path: Path) -> None:
    or_query = build_fts_query("SessionStart memory_save", "OR")
    assert '"Session"' in or_query and '"Start"' in or_query
    assert '"memory"' in or_query and '"save"' in or_query
    assert recency_boost("2099-01-01T00:00:00Z") >= recency_boost("2020-01-01T00:00:00Z")

    db_path = tmp_path / "memory.sqlite"
    ws = tmp_path / "proj"
    ws.mkdir()
    with MemoryStore(db_path) as store:
        store.upsert_session(
            conversation_id="main-1",
            source_app="antigravity",
            workspace_path=str(ws),
            title="Main Chat",
            summary="Primary user task",
            user_goal="",
            key_outcomes="",
            files_touched=[],
            transcript_path="",
            step_count=4,
            last_indexed_step=3,
            last_modified_at="2026-12-06T00:00:00Z",
            created_at="2026-12-06T00:00:00Z",
            nesting_depth=0,
        )
        store.upsert_session(
            conversation_id="sub-1",
            source_app="antigravity",
            workspace_path=str(ws),
            title="Subagent Helper",
            summary="Nested worker",
            user_goal="",
            key_outcomes="",
            files_touched=[],
            transcript_path="",
            step_count=4,
            last_indexed_step=3,
            last_modified_at="2026-12-07T00:00:00Z",
            created_at="2026-12-07T00:00:00Z",
            parent_conversation_id="main-1",
            nesting_depth=1,
        )
        default_sessions = store.list_recent_sessions(workspace_path=str(ws))
        assert [s["conversation_id"] for s in default_sessions] == ["main-1"]
        all_sessions = store.list_recent_sessions(workspace_path=str(ws), include_subagents=True)
        assert [s["conversation_id"] for s in all_sessions] == ["main-1", "sub-1"]


def test_older_workspace_not_hidden_by_250_newer_sessions(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.sqlite"
    old_ws = tmp_path / "old_project"
    other_ws = tmp_path / "busy_project"
    old_ws.mkdir()
    other_ws.mkdir()

    with MemoryStore(db_path) as store:
        store.upsert_session(
            conversation_id="old-proj-1",
            source_app="antigravity",
            workspace_path=str(old_ws),
            title="Old Project Session",
            summary="Important older session",
            user_goal="Build map",
            key_outcomes="Done",
            files_touched=["map.tsx"],
            transcript_path="",
            step_count=4,
            last_indexed_step=3,
            last_modified_at="2026-05-01T00:00:00Z",
            created_at="2026-05-01T00:00:00Z",
        )
        for i in range(250):
            store.upsert_session(
                conversation_id=f"busy-{i}",
                source_app="antigravity",
                workspace_path=str(other_ws),
                title=f"Busy {i}",
                summary="Newer unrelated chat",
                user_goal="",
                key_outcomes="",
                files_touched=[],
                transcript_path="",
                step_count=1,
                last_indexed_step=0,
                last_modified_at=f"2026-12-07T00:{i // 60:02d}:{i % 60:02d}Z",
                created_at="2026-12-07T00:00:00Z",
            )
        recalled = store.list_recent_sessions(workspace_path=str(old_ws), limit=5)
        assert [s["conversation_id"] for s in recalled] == ["old-proj-1"]


def test_clean_extracted_path_and_schema_v3_migration(tmp_path: Path) -> None:
    import json
    import sqlite3
    from one_memory.config import clean_extracted_path, clean_file_list

    assert clean_extracted_path("app/%28dashboard%29/page.tsx.") == "app/(dashboard)/page.tsx"
    assert clean_extracted_path("app/api/reports/[id]/route.ts)") == "app/api/reports/[id]/route.ts"
    assert clean_extracted_path("components/bar.tsx#L12-L40") == "components/bar.tsx"
    assert clean_file_list(
        [
            "components/filters.tsx",
            "components/filters.tsx.",
            "app/%28dashboard%29/page.tsx)",
            ".system_generated/steps/12/output.txt",
        ]
    ) == ["components/filters.tsx", "app/(dashboard)/page.tsx"]

    db_path = tmp_path / "legacy_v2.sqlite"
    ws = tmp_path / "ws"
    ws.mkdir()
    with MemoryStore(db_path) as store:
        store.upsert_session(
            conversation_id="c-dirty",
            source_app="antigravity",
            workspace_path=str(ws),
            title="Dirty paths",
            summary="Testing migration",
            user_goal="Clean paths",
            key_outcomes="Done",
            files_touched=["a.ts"],
            transcript_path="",
            step_count=1,
            last_indexed_step=0,
            last_modified_at="2026-12-07T00:00:00Z",
            created_at="2026-12-07T00:00:00Z",
        )
        store.insert_turns(
            "c-dirty",
            str(ws),
            [{"step_index": 0, "role": "user", "content": "check file", "files": ["a.ts"]}],
        )

    # Simulate legacy v2 rows containing dirty URL-encoded & punctuated paths
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "UPDATE sessions SET files_touched_json = ? WHERE conversation_id = ?",
        (json.dumps(["a.ts", "a.ts.", "app/%28dash%29/page.tsx)"]), "c-dirty"),
    )
    conn.execute(
        "UPDATE turns SET files_json = ? WHERE conversation_id = ?",
        (json.dumps(["a.ts.", "app/%28dash%29/page.tsx)"]), "c-dirty"),
    )
    conn.execute("UPDATE meta SET value = '2' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()

    with MemoryStore(db_path) as store:
        assert store.get_meta("schema_version") == "5"
        sess = store.get_session("c-dirty")
        assert sess["files_touched"] == ["a.ts", "app/(dash)/page.tsx"]
        turns = store.get_session_turns("c-dirty")
        assert turns[0]["files"] == ["a.ts", "app/(dash)/page.tsx"]
