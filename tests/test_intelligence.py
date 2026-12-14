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
from one_memory.quality import TIE_BAND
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
    exact_factors = call("explain", query="billing queue region", memory_id=exact)["factors"]
    # The decision keeps its bonuses, but its lexical deficit is larger than the whole tie band.
    assert factors["importance"] > 0
    assert exact_factors["lexical"] - factors["lexical"] > TIE_BAND
    assert explanation["score"] == pytest.approx(sum(factors.values()), abs=1e-5)
    # Equal similarity leaves the lexical difference in charge.
    fake = Mock()
    fake.search.return_value = [{"doc_kind": "memory", "id": mid, "similarity": .5} for mid in (decision, exact)]
    ranked = hybrid_search(cfg, "billing queue region", workspace_path=ws, scope="workspace",
                           vector_store=fake)["memories"]
    assert ranked[0]["id"] == exact
    assert next(m for m in ranked if m["id"] == decision)["ranking"]["semantic"] > 0


class FakeVectors:
    """Ranks documents by fixed similarity like ZvecVectorStore.search: the top results of
    one kind or all kinds, then memories ranked alone, then requested IDs. No path filters."""

    def __init__(self, similarities, kinds=None):
        self.similarities, self.kinds = similarities, kinds or {}

    def available(self):
        return True

    def search(self, query, *, topk=12, doc_kind="", memory_topk=0, score_ids=None, **_):
        def top(k, kind):
            pairs = [(key, sim) for key, sim in self.similarities.items()
                     if not kind or self.kinds.get(key, "memory") == kind]
            return sorted(pairs, key=lambda pair: -pair[1])[:k]

        hit = lambda key, **marks: {"doc_kind": self.kinds.get(key, "memory"), "id": key, "source_id": key,
                                    "similarity": self.similarities[key], **marks}
        hits = [hit(key) for key, _ in top(topk, doc_kind)]
        if memory_topk and not doc_kind:
            ranked = {h["id"] for h in hits}
            hits += [hit(key, memory_pass=True) for key, _ in top(memory_topk, "memory") if key not in ranked]
        ranked = {h["id"] for h in hits}
        return hits + [hit(key, scored_only=True) for key in dict.fromkeys(score_ids or [])
                       if key not in ranked and key in self.similarities]


def vectors(similarities):
    return FakeVectors(similarities)


@pytest.mark.parametrize("decision_first", [True, False])
def test_bonuses_never_outrank_a_clearly_better_match(cfg, tmp_path, decision_first):
    ws, old = str(tmp_path), "2025-01-03T00:00:00Z"
    query = "atlas release channel"
    decisions = ["We decided the team documents every atlas release channel change in the wiki together "
                 "with onboarding notes, review owners and the quarterly planning template"]
    # In a small project every query word is common, so BM25 gives them almost no weight.
    decisions += [f"{pair} owner = J7K9" for pair in ("atlas release", "atlas channel", "release channel")]
    with MemoryStore(cfg.db_path) as db:
        save = lambda text, **kw: db.save_memory(text, workspace_path=ws, updated_at=old, **kw)["id"]
        if decision_first:
            ids = [save(text, category="decision") for text in decisions]
        exact = save(f"{query} = Z13", source_type="auto_stop")
        if not decision_first:
            ids = [save(text, category="decision") for text in decisions]
    keyword = hybrid_search(cfg, query, workspace_path=ws, scope="workspace", use_vectors=False)["memories"]
    assert keyword[0]["id"] == exact
    sims = {exact: .884, ids[0]: .701, **{mid: .77 for mid in ids[1:]}}
    hybrid = hybrid_search(cfg, query, workspace_path=ws, scope="workspace", vector_store=vectors(sims))
    assert hybrid["memories"][0]["id"] == exact
    for item in hybrid["memories"]:
        bonus = sum(v for k, v in item["ranking"].items() if k not in ("lexical", "semantic") and v > 0)
        assert bonus <= TIE_BAND + 1e-9


@pytest.mark.parametrize("decision_first", [True, False])
def test_bonuses_decide_near_ties_and_recency_comes_last(cfg, tmp_path, decision_first):
    ws, query = str(tmp_path), "proxy cache port"
    today = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with MemoryStore(cfg.db_path) as db:
        note = lambda code: db.save_memory(f"{query} = {code}", workspace_path=ws, source_type="auto_stop",
                                           updated_at=today)["id"]
        notes = [note("Z13")] if decision_first else []
        decision = db.save_memory(f"{query} = J7K9", workspace_path=ws, category="decision",
                                  updated_at="2025-01-01T00:00:00Z")["id"]
        notes += [note("A28")] + ([] if decision_first else [note("Z13")])
    keyword = hybrid_search(cfg, query, workspace_path=ws, scope="workspace", use_vectors=False)["memories"]
    assert keyword[0]["id"] == decision
    # Newer notes that embed slightly closer to the query are still a tie on relevance.
    sims = {decision: .876, notes[0]: .893, notes[1]: .884}
    hybrid = hybrid_search(cfg, query, workspace_path=ws, scope="workspace", vector_store=vectors(sims))
    assert hybrid["memories"][0]["id"] == decision
    assert hybrid["memories"][1]["ranking"]["freshness"] > 0 == hybrid["memories"][0]["ranking"]["freshness"]


def test_semantic_only_match_wins_only_with_a_large_similarity_lead(cfg, tmp_path):
    ws, query = str(tmp_path), "freeze during long chats"
    with MemoryStore(cfg.db_path) as db:
        wording = db.save_memory("Long chats freeze the export during review", workspace_path=ws)["id"]
        meaning = db.save_memory("The UI hangs once a conversation passes 500 messages", workspace_path=ws)["id"]
    run = lambda sims: hybrid_search(cfg, query, workspace_path=ws, scope="workspace",
                                     vector_store=vectors(sims))["memories"][0]["id"]
    assert run({meaning: .92, wording: .45}) == meaning
    assert run({meaning: .80, wording: .70}) == wording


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
              "content": str(i) + "x" * 100, "score": 4, "all_terms_matched": True} for i in range(5)]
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


def test_keyword_hit_outside_top_vectors_uses_its_own_similarity(cfg, tmp_path):
    ws, query = str(tmp_path), "atlas release channel"
    with MemoryStore(cfg.db_path) as db:
        wording = db.save_memory("Atlas release channel notes live in the old wiki", workspace_path=ws)["id"]
        meaning = db.save_memory("Builds reach testers through the beta ring first", workspace_path=ws)["id"]
    # Conversation chunks fill the top results, so the keyword hit is scored on request.
    turns = {f"turn:elsewhere:{i}:0": .95 for i in range(15)}
    fake = FakeVectors({**turns, meaning: .93, wording: .40}, kinds={key: "turn" for key in turns})
    ranked = hybrid_search(cfg, query, workspace_path=ws, scope="workspace", vector_store=fake)["memories"]
    assert ranked[0]["id"] == meaning
    hit = next(m for m in ranked if m["id"] == wording)
    assert hit["scored_similarity"] == .40
    # The prompt hook's relevance gate reads vector_similarity, so it stays unset.
    assert "vector_similarity" not in hit
    assert hit["ranking"]["semantic"] == pytest.approx(.7 * .40)


def test_memory_crowded_out_by_turns_is_recalled_by_meaning(cfg, tmp_path):
    ws, query = str(tmp_path), "atlas release channel"
    with MemoryStore(cfg.db_path) as db:
        wording = db.save_memory("Atlas release channel notes live in the old wiki", workspace_path=ws)["id"]
        meaning = db.save_memory("Builds reach testers through the beta ring first", workspace_path=ws)["id"]
        foreign = db.save_memory("Beta ring builds ship on Fridays",
                                 workspace_path=str(tmp_path.parent / f"{tmp_path.name}-other"))["id"]
    # More conversation chunks outrank every memory than any mixed top-k holds.
    turns = {f"turn:elsewhere:{i}:0": .95 for i in range(30)}
    fake = FakeVectors({**turns, meaning: .90, foreign: .92, wording: .40}, kinds={key: "turn" for key in turns})
    assert {h["doc_kind"] for h in fake.search(query, topk=12)} == {"turn"}
    result = hybrid_search(cfg, query, workspace_path=ws, scope="workspace", limit=5, vector_store=fake)
    assert result["vector_search_used"]
    # Shares no word with the query, so only the memory-only vector pass finds it.
    # A stale vector from another project does not pass the SQLite workspace check.
    assert [m["id"] for m in result["memories"]] == [meaning, wording]
    hit = result["memories"][0]
    assert hit["scored_similarity"] == .90
    assert hit["ranking"]["semantic"] == pytest.approx(.7 * .90)
    # It did not beat the turns, so the prompt hook's relevance gate does not see it.
    assert "vector_similarity" not in hit and hit["rrf_score"] == 0


def test_hook_recall_keeps_its_slots_for_memories_its_gate_admits(cfg, tmp_path, monkeypatch):
    ws, query = str(tmp_path), "proxy cache port"
    with MemoryStore(cfg.db_path) as db:
        save = lambda text: db.save_memory(text, workspace_path=ws)["id"]
        exact = save("proxy cache port = 8080")
        wordy = save("proxy cache port notes from the long migration review covering dashboards, owners, "
                     "schedules, rollback plans and many other details")
        meanings = [save(f"Edge relay listens on socket 90{n}") for n in range(5)]
    turns = {f"turn:elsewhere:{i}:0": .95 for i in range(30)}
    fake = FakeVectors({**turns, exact: .60, wordy: .45, **dict.fromkeys(meanings, .80)},
                       kinds=dict.fromkeys(turns, "turn"))
    # Search ranks closer meanings above a weak match of every query word.
    found = [m["id"] for m in hybrid_search(cfg, query, workspace_path=ws, scope="workspace", limit=5,
                                            vector_store=fake)["memories"]]
    assert found[0] == exact and wordy not in found and set(found[1:]) < set(meanings)
    # The hook's gate admits every full keyword match but nothing found by meaning alone.
    server = MemoryMCPServer(cfg)
    server._vector_store = fake
    hits = server.recall_for_hook({"query": query, "workspace_path": ws})
    assert [m["id"] for m in hits["memories"]] == [exact, wordy]
    monkeypatch.setattr("one_memory.hooks._query_warm_recall_socket", lambda *a, **kw: hits)
    text = handle_pre_invocation({"cwd": ws, "session_id": "s", "prompt": query}, cfg,
                                 harness="codex")["hookSpecificOutput"]["additionalContext"]
    assert exact in text and wordy in text


def test_hook_admits_partial_keyword_matches_only_with_more_evidence(cfg, tmp_path, monkeypatch):
    ws, query = str(tmp_path), "how does the nightly backup job rotate archives"
    with MemoryStore(cfg.db_path) as db:
        save = lambda text, **kw: db.save_memory(text, workspace_path=ws, **kw)["id"]
        close = save("Backup archives older than 14 days are pruned by the rotate script")
        loose = save("The job board page shows open roles")
        noted = save("Nightly backup rotation keeps 14 archives", source_type="auto_stop")
        meaning = save("Snapshots are copied to cold storage every evening")
    # Turns fill the mixed results, as on real data, so memories carry their own similarity.
    turns = {f"turn:elsewhere:{i}:0": .95 for i in range(30)}
    fake = FakeVectors({**turns, close: .70, loose: .40, noted: .72, meaning: .90}, kinds=dict.fromkeys(turns, "turn"))
    server = MemoryMCPServer(cfg)
    server._vector_store = fake
    hits = server.recall_for_hook({"query": query, "workspace_path": ws})
    by_id = {m["id"]: m for m in hits["memories"]}
    assert {close, loose, noted} <= set(by_id) and meaning not in by_id
    assert not any(by_id[i]["all_terms_matched"] or "vector_similarity" in by_id[i] for i in (close, loose, noted))
    monkeypatch.setattr("one_memory.hooks._query_warm_recall_socket", lambda *a, **kw: hits)
    text = handle_pre_invocation({"cwd": ws, "session_id": "s", "prompt": query}, cfg,
                                 harness="codex")["hookSpecificOutput"]["additionalContext"]
    # A partial match close in meaning is injected. One sharing a word, an automatic note
    # without a full match, and a memory found by meaning alone are not.
    assert close in text
    assert loose not in text and noted not in text and meaning not in text


def test_vector_store_ranks_memories_apart_from_turns(cfg, tmp_path):
    from one_memory.vector_store import ZvecVectorStore

    embedder = Mock()
    vecs = {"turn:chat:0:0": [1.0, 0.0, 0.0, 0.0], "turn:chat:1:0": [0.96, 0.28, 0.0, 0.0],
            "mem_a": [0.8, 0.6, 0.0, 0.0], "mem_b": [0.6, 0.8, 0.0, 0.0], "mem_c": [0.0, 1.0, 0.0, 0.0]}
    embedder.embed_documents.side_effect = lambda texts: [vecs[t] for t in texts]
    embedder.embed_query.return_value = [1.0, 0.0, 0.0, 0.0]
    store = ZvecVectorStore(replace(cfg, enable_vectors=True), embedder=embedder)
    store.upsert_items([{"id": key, "text": key, "doc_kind": "turn" if key.startswith("turn:") else "memory",
                         "scope": "workspace", "workspace_path": str(tmp_path), "repo_root": "",
                         "category": "fact", "source_id": key} for key in vecs])
    hits = store.search("q", workspace_path=str(tmp_path), topk=2, memory_topk=2, score_ids=["mem_a", "mem_c"])
    assert [(h["id"], h["similarity"], h.get("memory_pass"), h.get("scored_only")) for h in hits] == [
        ("turn:chat:0:0", 1.0, None, None), ("turn:chat:1:0", .96, None, None),
        ("mem_a", .8, True, None), ("mem_b", .6, True, None), ("mem_c", 0.0, None, True)]
    assert embedder.embed_query.call_count == 1
    # A query for one kind has nothing to add.
    assert [h["id"] for h in store.search("q", workspace_path=str(tmp_path), doc_kind="turn", topk=1,
                                          memory_topk=2)] == ["turn:chat:0:0"]


def test_vector_store_scores_requested_ids_outside_top_results(cfg, tmp_path):
    from one_memory.vector_store import ZvecVectorStore

    embedder = Mock()
    vecs = {"a": [1.0, 0.0, 0.0, 0.0], "b": [0.0, 1.0, 0.0, 0.0], "c": [0.6, 0.8, 0.0, 0.0]}
    embedder.embed_documents.side_effect = lambda texts: [vecs[t] for t in texts]
    embedder.embed_query.return_value = [1.0, 0.0, 0.0, 0.0]
    store = ZvecVectorStore(replace(cfg, enable_vectors=True), embedder=embedder)
    store.upsert_items([{"id": f"mem_{k}", "text": k, "doc_kind": "memory", "scope": "workspace",
                         "workspace_path": str(tmp_path), "repo_root": "", "category": "fact",
                         "source_id": f"mem_{k}"} for k in vecs])
    hits = store.search("q", workspace_path=str(tmp_path), topk=1, score_ids=["mem_a", "mem_c", "mem_b", "mem_x"])
    assert (hits[0]["id"], hits[0]["similarity"], hits[0].get("scored_only")) == ("mem_a", 1.0, None)
    assert {(h["id"], h["similarity"], h["scored_only"]) for h in hits[1:]} == {
        ("mem_c", 0.6, True), ("mem_b", 0.0, True)}
