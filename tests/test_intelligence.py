"""Isolation, source evidence, priority overrides, context packing and socket failover."""

import json
import time
from dataclasses import replace
from unittest.mock import Mock

import pytest

from one_memory.config import MemoryConfig
from one_memory.db import MemoryStore
from one_memory.doctor import background_audit, diagnostics
from one_memory.hooks import _query_warm_recall_socket, handle_pre_invocation
from one_memory.mcp_server import MemoryMCPServer, RecallSocketServer
from one_memory.search import hybrid_search


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    for key in ("DIR", "DB", "ZVEC_DIR", "RECALL_SOCK", "GEMINI_HOME", "CLAUDE_HOME", "CODEX_HOME"):
        monkeypatch.setenv("ONE_MEMORY_" + key, str(tmp_path / key))
    monkeypatch.setenv("ONE_MEMORY_ENABLE_VECTORS", "false")
    return MemoryConfig.load()


@pytest.fixture
def call(cfg, tmp_path):
    server = MemoryMCPServer(cfg)
    def invoke(tool, **args):
        params = {"name": "memory_" + tool, "arguments": {"workspace_path": str(tmp_path), **args}}
        res = server.handle_request({"id": 1, "method": "tools/call", "params": params})["result"]
        text = res["content"][0]["text"]
        if res["isError"]:
            raise ValueError(text)
        return json.loads(text)
    return invoke


def test_history_observations_and_corrections(cfg, tmp_path, call):
    with MemoryStore(cfg.db_path) as db:
        for app in ("codex", "claude-code", "codex"):
            old = db.save_memory("Queue = Redis", workspace_path=str(tmp_path), source_app=app,
                                 source_conversation_id=app)["id"]
        new = db.save_memory("Queue = SQLite", replaces_id=old, workspace_path=str(tmp_path))["id"]
    rows = call("history", memory_id=new)["observations"]
    assert [r["id"] for r in rows] == [old, old, new]
    assert {r["app"] for r in rows[:2]} == {"codex", "claude-code"}
    assert not call("conflicts")["total"]
    with pytest.raises(ValueError):
        call("history", memory_id=new, workspace_path=str(tmp_path.parent / "different"))
    with pytest.raises(ValueError):
        call("feedback", memory_id=new, value="incorrect", scope="global")
    assert call("health")["active_memories"] == 1


def test_conflicts_and_ranking(cfg, tmp_path, call):
    ws = str(tmp_path)
    with MemoryStore(cfg.db_path) as db:
        a = db.save_memory("Queue region = east", workspace_path=ws, category="decision")["id"]
        b = db.save_memory("Queue region = west", workspace_path=ws, source_type="auto_stop")["id"]
        for text in ["Never cache tokens", "Always cache tokens"]:
            db.save_memory(text, workspace_path=ws)
    assert call("conflicts")["total"] == 2
    assert call("explain", query="queue region", memory_id=a)["rank"] == 1
    call("feedback", memory_id=b, value="useful")
    explanation = call("explain", query="queue region", memory_id=b)
    assert explanation["rank"] == 1 and explanation["factors"]["feedback"] > 0
    call("feedback", memory_id=a, value="incorrect")
    assert call("conflicts")["total"] == 1
    assert not call("handover")["decisions"]
    fake = Mock()
    fake.search.return_value = [{"doc_kind": "memory", "id": a, "similarity": .99}]
    assert not hybrid_search(cfg, "nomatchxyz", workspace_path=ws, vector_store=fake)["memories"]
    call("feedback", memory_id=a, value="clear")
    assert call("handover")["decisions"][0]["id"] == a
    with pytest.raises(ValueError):
        call("feedback", memory_id=a, value="invalid")


@pytest.mark.parametrize("decision_first", [True, False])
def test_priors_break_ties_but_not_better_matches(cfg, tmp_path, call, decision_first):
    ws, old = str(tmp_path), "2025-01-03T00:00:00Z"
    with MemoryStore(cfg.db_path) as db:
        tie = [("Atlas channel = J7K9", "decision", "explicit"), ("Atlas channel = Z13", "fact", "auto_stop")]
        ids = {text: db.save_memory(text, workspace_path=ws, category=cat, source_type=src, updated_at=old)["id"]
               for text, cat, src in (tie if decision_first else tie[::-1])}
        exact = db.save_memory("Billing queue region = east", workspace_path=ws, source_type="auto_stop",
                               updated_at=old)["id"]
        decision = db.save_memory("We decided billing ownership moves to the platform team", workspace_path=ws,
                                  category="decision", updated_at=old)["id"]
        db.save_memory("Billing dashboards moved to the platform team today", workspace_path=ws,
                       source_type="auto_stop")
    first = lambda q: hybrid_search(cfg, q, workspace_path=ws, scope="workspace")["memories"][0]["id"]
    # Equal matches: the explicit decision wins whichever was saved first.
    assert first("atlas channel") == ids["Atlas channel = J7K9"]
    # A decision or a fresh note sharing one word cannot outrank the memory that matched every word.
    assert first("billing queue region") == exact
    explanation = call("explain", query="billing queue region", memory_id=decision)
    factors = explanation["factors"]
    assert factors["importance"] > 0 and factors["partial_match"] < 0
    assert explanation["score"] == pytest.approx(sum(factors.values()), abs=1e-5)
    # With semantic hits, a one-word match keeps its vector evidence but not its standing factors.
    fake = Mock()
    fake.search.return_value = [{"doc_kind": "memory", "id": mid, "similarity": .5} for mid in (decision, exact)]
    ranked = hybrid_search(cfg, "billing queue region", workspace_path=ws, scope="workspace",
                           vector_store=fake)["memories"]
    assert ranked[0]["id"] == exact
    assert next(m for m in ranked if m["id"] == decision)["ranking"]["partial_match"] < 0


def test_reversible_groups_and_safe_literals(cfg, tmp_path, call):
    with MemoryStore(cfg.db_path) as db:
        for text in ["Use pytest for verification", "Use pytest for verification.", "Use /tmp/a", "Use /tmp/b",
                     "Use python 3.12", "Use python 3.13", "Never use pytest for verification"]:
            db.save_memory(text, workspace_path=str(tmp_path))
    groups = call("consolidate")["groups"]
    assert len(groups) == 1 and groups[0]["count"] == 2
    mid = groups[0]["ids"][0]
    assert len(call("list")["memories"]) == 6
    call("consolidate", action="separate", memory_id=mid)
    assert len(call("list")["memories"]) == 7
    call("consolidate", action="group", memory_id=mid)
    assert len(call("list")["memories"]) == 6


def test_history_backfill_and_audit(cfg, tmp_path, monkeypatch):
    with MemoryStore(cfg.db_path) as db:
        db.save_memory("Existing decision", workspace_path=str(tmp_path))
        db.conn.execute("DELETE FROM observations")
        db.set_meta("schema_version", "4")
    with MemoryStore(cfg.db_path) as db:
        assert db.conn.execute("SELECT count(*) FROM observations").fetchone()[0] == 1
    monkeypatch.setattr("one_memory.doctor.audit_vectors", lambda *a: {"sessions": ["private"]})
    background_audit(cfg)
    report = diagnostics(cfg)
    assert report["last_background_audit"]["missing"] == {"sessions": 1}
    assert "private" not in str(report["last_background_audit"])


def test_socket_failover_and_rebind(cfg):
    def eventually(check):
        until = time.monotonic() + 2
        while time.monotonic() < until:
            if check():
                return
            time.sleep(.02)
        pytest.fail("No elected listener")
    first, second = [RecallSocketServer(MemoryMCPServer(cfg), cfg.recall_socket_path) for _ in range(2)]
    first.supervise(.04)
    second.supervise(.04)
    try:
        assert first._sock and not second._sock
        first.close()
        eventually(lambda: second._sock and cfg.recall_socket_path.exists())
        cfg.recall_socket_path.unlink()
        eventually(lambda: _query_warm_recall_socket(cfg, query="", workspace_path="", exclude_conversation_id=""))
    finally:
        first.close()
        second.close()
    cfg.recall_socket_path.write_text("preserve")
    assert not RecallSocketServer(MemoryMCPServer(cfg), cfg.recall_socket_path).start()
    assert cfg.recall_socket_path.read_text() == "preserve"


def test_hook_mixes_passages_and_facts(cfg, tmp_path, monkeypatch):
    facts = [{"id": f"mem_{i}", "category": "convention", "scope": "workspace", "source_type": "explicit",
              "content": str(i) + "x" * 100, "score": 4} for i in range(5)]
    turn = {"conversation_id": "prev", "step_index": 0, "role": "user", "snippet": "specific context", "score": 5}
    monkeypatch.setattr("one_memory.hooks._query_warm_recall_socket", lambda *a, **kw: {"memories": facts, "turns": [turn]})
    result = handle_pre_invocation({"cwd": str(tmp_path), "session_id": "new", "prompt": "specific context"},
                                   replace(cfg, preinvocation_char_budget=405), harness="codex")
    text = result["hookSpecificOutput"]["additionalContext"]
    assert len(text) <= 405 and "mem_0" in text and "specific context" in text


def test_corrections_require_review_and_temporary_rules_are_skipped(cfg, tmp_path, call):
    from one_memory.extractor import extract_memories
    text = "Correction: The default queue is violet."
    assert not extract_memories([{"role": "assistant", "content": text}])
    assert not extract_memories([{"role": "user", "content": "For this chat only, always use yellow."}])
    correction, = extract_memories([{"role": "user", "content": text}])
    with MemoryStore(cfg.db_path) as db:
        db.save_memory("The default queue is green.", workspace_path=str(tmp_path), category="decision")
        db.save_memory(**correction, workspace_path=str(tmp_path), source_type="auto_stop")
    assert call("conflicts")["conflicts"][0]["subject"] == "default queue"
    assert len(call("handover")["decisions"]) == 2


def test_runner_aliases_keep_negations_and_different_commands(cfg, tmp_path, call):
    with MemoryStore(cfg.db_path) as db:
        for text in ("Use pytest for running tests", "Project tests should run using pytest",
                     "Use pytest -k smoke for testing", "Never use pytest for testing", "Use vitest for testing"):
            db.save_memory(text, workspace_path=str(tmp_path))
    assert call("consolidate")["groups"][0]["count"] == 2
    assert len(call("list")["memories"]) == 4
