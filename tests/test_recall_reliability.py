"""Regression coverage for extraction, project isolation, hooks and recoverable writes."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from one_memory.cli import main
from one_memory.config import MemoryConfig
from one_memory.db import MemoryStore
from one_memory.doctor import diagnostics
from one_memory.extractor import extract_memories
from one_memory.hooks import handle_pre_invocation, handle_session_start
from one_memory.importer import sync_pending_vectors
from one_memory.mcp_server import MemoryMCPServer
from one_memory.search import hybrid_search
from one_memory.transcript import clean_assistant_content, clean_user_content, indexed_chunks
from one_memory.vector_store import ZvecVectorStore


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    for key in ("DIR", "GEMINI_HOME", "DB", "ZVEC_DIR", "CODEX_HOME", "CLAUDE_HOME", "RECALL_SOCK"):
        monkeypatch.setenv("ONE_MEMORY_" + key, str(tmp_path / key))
    monkeypatch.setenv("ONE_MEMORY_ENABLE_VECTORS", "false")
    return MemoryConfig.load()


def session(db, ws, cid, text):
    db.upsert_session(
        conversation_id=cid, workspace_path=ws, title=text, summary=text,
        user_goal="", key_outcomes="", source_app="codex", files_touched=[], transcript_path="",
        step_count=1, last_indexed_step=0, created_at="2026-12-10", last_modified_at="2026-12-11",
    )
    db.insert_turns(cid, ws, [{"role": "user", "step_index": 0, "content": text}])


def test_scope_precedes_all_three_fts_limits(cfg, tmp_path):
    ws = str(tmp_path / "app_%")
    other = str(tmp_path / "appXother")
    with MemoryStore(cfg.db_path) as db:
        for i in range(85):
            db.save_memory(f"bridgeword {i}", workspace_path=other)
            session(db, other, f"external{i}", "bridgeword")
        text = "project details " * 100 + "bridgeword matching passage"
        mid = db.save_memory(text, workspace_path=ws)["id"]
        session(db, ws, "mine", text)
        result = db.search("bridgeword", workspace_path=ws, scope="workspace")
        assert [m["id"] for m in result["memories"]] == [mid]
        assert [s["conversation_id"] for s in result["sessions"]] == ["mine"]
        assert [t["conversation_id"] for t in result["turns"]] == ["mine"]
        assert "bridgeword" in result["turns"][0]["snippet"][:220]
        assert not any(db.search("bridgeword", scope="workspace").values())
        assert not db.search("the", scope="global")["sessions"]


def test_narrow_category_before_limit_and_dedup_and_or(cfg, tmp_path):
    ws = str(tmp_path)
    with MemoryStore(cfg.db_path) as db:
        for i in range(65):
            db.save_memory(f"bridgeword red {i}", workspace_path=ws, category="todo")
        db.save_memory("bridgeword red with additional details", workspace_path=ws, category="fact")
        db.save_memory("bridgeword", workspace_path=ws, category="fact")
        matches = db.search("bridgeword red", category="fact", workspace_path=ws)["memories"]
        assert len({m["id"] for m in matches}) == len(matches) == 2
        assert sum(m["all_terms_matched"] for m in matches) == 1


@pytest.mark.parametrize("line", [
    "> `Remember that staging previews always use port 4321.`",
    "Chat #1: We decided to migrate all storage to a test database.",
    "| sample | Root cause was a stale authentication cookie. |",
    "Example prompt: We decided to publish the secrets file.",
    "Always use this fake database for this test only.",
    "I suggest you always use the sample configuration.",
])
def test_example_text_is_not_a_convention(line):
    assert not extract_memories([{"role": "assistant", "content": line}])


def test_extraction_retains_real_facts_and_canonicalizes_commands(tmp_path):
    ws = str(tmp_path / "repo")
    result = extract_memories([
        {"role": "user", "content": "Always use the local SQLite database for tests."},
        {"role": "assistant", "content": "Root cause was a missing local database."},
    ], workspace_path=ws, tool_commands=[f"pytest -q {ws}/tests", "pytest ./tests", "pytest -v tests"])
    assert [m["category"] for m in result] == ["preference", "bugfix", "convention"]
    assert result[-1]["content"].endswith("`pytest tests`")


def test_previous_recall_does_not_feed_back_into_transcripts():
    text = '<ONE_MEMORY type="recall">Remember that sample text.</ONE_MEMORY>\nActual message'
    assert clean_user_content(text) == clean_assistant_content(text) == "Actual message"


def test_existing_examples_and_duplicates_are_reversibly_filtered(cfg, tmp_path):
    ws = str(tmp_path)
    quote = "> Always use the example port in the tutorial."
    with MemoryStore(cfg.db_path) as db:
        for text in [quote, "Project verification command observed: `pytest tests`",
                     f"Project verification command observed: `pytest {ws}/tests`"]:
            db.save_memory(text, workspace_path=ws, source_type="auto_stop")
        assert len(db.list_memories(workspace_path=ws)) == 1
        assert not db.search("tutorial", workspace_path=ws)["memories"]
        assert len(db.search("pytest", workspace_path=ws)["memories"]) == 1
        report = diagnostics(cfg)
        assert report["active_memories"] == 3
        assert report["filtered_examples"] == report["duplicate_commands"] == 1
        assert quote not in json.dumps(report)
        db.save_memory(quote, workspace_path=ws, source_type="explicit", source_app="codex")
        promoted = db.search("tutorial", workspace_path=ws)["memories"][0]
        assert promoted["source_type"] == "explicit" and promoted["source_app"] == "codex"


def test_budget_records_only_delivered_facts_and_compaction_resets(cfg, tmp_path):
    ws = str(tmp_path)
    request = {"session_id": "chat", "cwd": ws}
    with MemoryStore(cfg.db_path) as db:
        ids = {db.save_memory(f"topic{i} " + "payload " * 25, workspace_path=ws)["id"] for i in range(8)}
        session(db, ws, "previous", "Earlier work")
        db.update_hook_state("chat", last_prompt_hash="old", add_injected_ids=["stale"])
    start = handle_session_start(dict(request, source="compact"), cfg, harness="codex", spawn_workers=False)
    text = start["hookSpecificOutput"]["additionalContext"]
    shown = {key for key in ids if key in text}
    assert 0 < len(shown) < len(ids)
    assert len(text) <= cfg.startup_char_budget
    with MemoryStore(cfg.db_path) as db:
        state = db.get_hook_state("chat")
        assert not state["last_prompt_hash"]
        assert set(state["injected_ids"]) == shown | {"sess:previous"}
    small = replace(cfg, preinvocation_char_budget=390)
    out = handle_pre_invocation(dict(request, prompt="payload topic5"), small, harness="codex")
    text = out["hookSpecificOutput"]["additionalContext"]
    assert len(text) <= 390
    with MemoryStore(cfg.db_path) as db:
        assert set(db.get_hook_state("chat")["injected_ids"]) == (
            shown | {"sess:previous"} | {key for key in ids if key in text}
        )


def test_missing_hook_workspace_does_not_disclose_sessions(cfg, tmp_path, monkeypatch):
    for key in ("CLAUDE_PROJECT_DIR", "ANTIGRAVITY_WORKSPACE_PATH"):
        monkeypatch.delenv(key, raising=False)
    with MemoryStore(cfg.db_path) as db:
        session(db, str(tmp_path), "elsewhere", "Project-specific work")
    assert not handle_session_start({}, cfg, spawn_workers=False)


@pytest.mark.parametrize("vectors", [True, False])
def test_keyword_only_hits_survive_warm_socket(cfg, tmp_path, monkeypatch, vectors):
    ws = str(tmp_path)
    with MemoryStore(cfg.db_path) as db:
        db.save_memory("Unique keyword rule", workspace_path=ws)
        session(db, ws, "prior", "Unique keyword episode")
    response = hybrid_search(cfg, "unique keyword", workspace_path=ws, use_vectors=False)
    response["vector_search_used"] = vectors
    monkeypatch.setattr("one_memory.hooks._query_warm_recall_socket", lambda *a, **kw: response)
    event = {"session_id": "next", "cwd": ws, "prompt": "unique keyword"}
    result = handle_pre_invocation(event, cfg, harness="codex")["hookSpecificOutput"]["additionalContext"]
    assert "Unique keyword rule" in result and "Unique keyword episode" in result
    assert not handle_pre_invocation(event, cfg)


def test_stale_vectors_cannot_cross_projects_or_restore_examples(cfg, tmp_path):
    ws = str(tmp_path / "here")
    other = str(tmp_path / "other")
    with MemoryStore(cfg.db_path) as db:
        session(db, other, "elsewhere", "Different repository")
        mid = db.save_memory("Elsewhere fact", workspace_path=other)["id"]
        example = db.save_memory("> Always use fake data.", workspace_path=ws, source_type="auto_stop")["id"]
        long_turn = "context " * 700 + "final section"
        session(db, ws, "mine", long_turn)
    vec = Mock()
    vec.search.return_value = [
        {"doc_kind": "memory", "id": mid, "similarity": 0.99},
        {"doc_kind": "memory", "id": example, "similarity": 0.98},
        {"doc_kind": "session", "source_id": "elsewhere", "similarity": 0.96},
        {"doc_kind": "turn", "id": "turn:elsewhere:0:0", "similarity": 0.95},
        {"doc_kind": "turn", "id": "turn:mine:0:3", "similarity": 0.94},
    ]
    res = hybrid_search(cfg, "unrelated", workspace_path=ws, vector_store=vec)
    assert not res["memories"] and not res["sessions"]
    assert [hit["snippet"] for hit in res["turns"]] == [indexed_chunks(long_turn)[3][:500]]


def test_partial_sync_retries_and_skips_ineligible_rows(cfg, tmp_path):
    vec = Mock()
    vec.needs_rebuild.return_value = False
    vec.upsert_items.return_value = 0
    with MemoryStore(cfg.db_path) as db:
        db.insert_turns("chat", str(tmp_path), [
            {"step_index": i, "role": "user", "content": content}
            for i, content in enumerate(["tiny", "Tool actions on:" + "x" * 80, "relevant " * 12])
        ])
        with pytest.raises(RuntimeError, match="Incomplete"):
            sync_pending_vectors(db, vec)
        assert diagnostics(cfg)["pending_vectors"]["eligible_turns"] == 1
        vec.upsert_items.side_effect = len
        assert sync_pending_vectors(db, vec) == 1
        assert sync_pending_vectors(db, vec) == 0
        assert not db.list_unsynced_turns()


def test_mcp_save_marks_only_successful_upserts(cfg, tmp_path):
    server = MemoryMCPServer(cfg)
    server._vector_store = Mock()
    server._vector_store.upsert_items.side_effect = [0, 1]
    for i in range(2):
        result = server._tool_save({"content": f"Observed rule {i}", "workspace_path": str(tmp_path)})
        assert result["vector_synced"] == bool(i)
    assert diagnostics(cfg)["pending_vectors"]["memories"] == 1


def test_failed_vector_open_preserves_index(cfg):
    vstore = ZvecVectorStore(cfg)
    cfg.zvec_dir.mkdir(parents=True)
    marker = cfg.zvec_dir / "existing"
    marker.write_text("still here")
    mock = Mock()
    mock.open.side_effect = OSError("transient")
    with pytest.raises(OSError, match="transient"):
        vstore._ensure_collection(mock, 3)
    assert marker.read_text() == "still here"


def test_doctor_missing_database_is_read_only(cfg, capsys):
    assert main(["doctor"]) == 1
    assert "error" in json.loads(capsys.readouterr().out)
    assert not cfg.db_path.exists()


def test_background_refresh_is_scoped_to_project(cfg, tmp_path, monkeypatch):
    from one_memory.importer import import_all_surfaces

    first, second = str(tmp_path / "first"), str(tmp_path / "second")
    import_all_surfaces(cfg, workspace_filter=first)
    spawn = Mock()
    monkeypatch.setattr("one_memory.hooks._spawn_background_cli", spawn)
    handle_session_start({"cwd": first}, cfg)
    spawn.assert_not_called()
    handle_session_start({"cwd": second}, cfg)
    spawn.assert_called_once_with(cfg, ["import", "--workspace", second])
    import_all_surfaces(cfg)
    handle_session_start({"cwd": second}, cfg)
    assert spawn.call_count == 1


def test_doctor_probes_version_without_counting_a_search(cfg):
    from one_memory import __version__
    from one_memory.mcp_server import RecallSocketServer

    with MemoryStore(cfg.db_path) as db:
        db.save_memory("Global memory should be untouched", scope="global")
    socket = RecallSocketServer(MemoryMCPServer(cfg), cfg.recall_socket_path)
    assert socket.start()
    try:
        report = diagnostics(cfg)
        assert report["warm_recall"] == {"responding": True, "server_version": __version__}
        with MemoryStore(cfg.db_path) as db:
            assert db.list_memories()[0]["access_count"] == 0
    finally:
        socket.close()


def test_vector_audit_detects_missing_ids_even_if_marked_synced(cfg, tmp_path, monkeypatch):
    cfg = replace(cfg, enable_vectors=True)
    embedder = Mock()
    embedder.embed_documents.side_effect = lambda texts: [[1.0, 0.0, 0.0, 0.0] for _ in texts]
    vector = ZvecVectorStore(cfg, embedder=embedder)
    with MemoryStore(cfg.db_path) as db:
        memory = db.save_memory("New project rule", workspace_path=str(tmp_path))
        session(db, str(tmp_path), "prior", "index this " * 100)
        sync_pending_vectors(db, vector)
    monkeypatch.setattr("one_memory.doctor.ZvecVectorStore", lambda _: vector)
    good = diagnostics(cfg, verify_vectors=True)
    assert good["expected_vectors"] == {"memories": 1, "sessions": 1, "turn_chunks": 2}
    assert not any(good["missing_vectors"].values())
    vector.delete_ids([memory["id"]])
    assert main(["doctor", "--verify-vectors"]) == 1
    bad = diagnostics(cfg, verify_vectors=True)
    assert bad["pending_vectors"]["memories"] == 0
    assert bad["missing_vectors"]["memories"] == 1


@pytest.fixture
def repair_index(cfg, monkeypatch):
    cfg = replace(cfg, enable_vectors=True)
    embedder = Mock()
    embedder.embed_documents.side_effect = lambda texts: [[1.0, 0.0, 0.0, 0.0] for _ in texts]
    vector = ZvecVectorStore(cfg, embedder=embedder)
    monkeypatch.setattr("one_memory.cli.ZvecVectorStore", lambda _: vector)
    return vector


def test_repair_scoped_preview_and_idempotence(cfg, tmp_path, repair_index, capsys):
    ws, other = str(tmp_path / "app_%"), str(tmp_path / "appXother")
    vector = repair_index
    with MemoryStore(cfg.db_path) as db:
        local = db.save_memory("Local fact", workspace_path=ws)["id"]
        shared = db.save_memory("Shared fact", scope="global")["id"]
        outside = db.save_memory("Other fact", workspace_path=other)["id"]
        session(db, ws, "chat:one", "private details " * 100)
        session(db, other, "outside", "private details " * 100)
        sync_pending_vectors(db, vector)
    vector.delete_ids([local, shared, outside, "sess:chat:one", "turn:chat:one:0:1",
                       "turn:chat:one:0:0", "sess:outside", "turn:outside:0:1"])
    args = ["sync-vectors", "--repair-missing", "--workspace", ws]
    vector.embedder.reset_mock()
    assert main(args + ["--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["missing_before"] == {"memories": 2, "sessions": 1, "turn_chunks": 2}
    vector.embedder.embed_documents.assert_not_called()
    assert not any(diagnostics(cfg)["pending_vectors"].values())
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["missing_before"] == preview["missing_before"]
    assert report["requeued"] == {"memories": 2, "sessions": 1, "turns": 1}
    assert report["vectors_written"] == 5
    assert not any(report["missing_after"].values())
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["vectors_written"] == 0
    assert main(["sync-vectors", "--repair-missing"]) == 0
    assert json.loads(capsys.readouterr().out)["requeued"] == {"memories": 1, "sessions": 1, "turns": 1}


def test_repair_turn_budget_leaves_retryable_work(cfg, tmp_path, repair_index, capsys):
    with MemoryStore(cfg.db_path) as db:
        for cid in ["a", "b"]:
            session(db, str(tmp_path), cid, "long enough for a turn embedding " * 3)
        sync_pending_vectors(db, repair_index)
    repair_index.delete_ids(["turn:a:0:0", "turn:b:0:0"])
    args = ["sync-vectors", "--repair-missing", "--max-turns", "1"]
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["missing_after"]["turn_chunks"] == 1
    assert diagnostics(cfg)["pending_vectors"]["eligible_turns"] == 1
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["requeued"]["turns"] == 0


def test_repair_dimension_change_preserves_index_and_queue(cfg, repair_index, capsys):
    with MemoryStore(cfg.db_path) as db:
        lost = db.save_memory("Needs repair", scope="global")["id"]
        kept = db.save_memory("Should survive", scope="global")["id"]
        sync_pending_vectors(db, repair_index)
    repair_index.delete_ids([lost])
    repair_index.embedder.embed_documents.side_effect = lambda texts: [[0.0, 1.0] for _ in texts]
    assert main(["sync-vectors", "--repair-missing"]) == 1
    assert "dimensions changed" in capsys.readouterr().err
    assert repair_index.missing_ids({"memories": [lost, kept]}) == {"memories": [lost]}
    assert diagnostics(cfg)["pending_vectors"]["memories"] == 1
