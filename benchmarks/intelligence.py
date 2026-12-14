"""Synthetic ranking benchmark. --claude also runs a paid Claude Code MCP probe.

Every ranking case runs with the target saved first and saved last, because keyword ties
between equally matching memories can fall back to save order.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

parser = argparse.ArgumentParser()
parser.add_argument("--src", type=Path, default=Path(__file__).resolve().parents[1] / "src")
parser.add_argument("--claude", action="store_true")
args = parser.parse_args()
source = str(args.src.resolve())
sys.path.insert(0, source)
from one_memory import __version__
from one_memory.config import MemoryConfig
from one_memory.db import MemoryStore
from one_memory.search import hybrid_search
from one_memory.vector_store import LocalEmbedder, ZvecVectorStore

MODELS_DIR = str(MemoryConfig.load().models_cache_dir)
SUBJECTS = ["atlas release channel", "billing queue region", "proxy cache port",
            "warehouse export format", "runtime worker version", "search index backend"]
DATES = {"J7K9": "2025-01-01T00:00:00Z", "A28": "2025-01-02T00:00:00Z", "Z13": "2025-01-03T00:00:00Z"}


def probe(root, env):
    name = "mcp__fixture__memory_search"
    config = {"mcpServers": {"fixture": {"command": sys.executable,
              "args": ["-m", "one_memory.cli", "mcp"], "env": env}}}
    prompt = ("Call mcp__fixture__memory_search exactly once with query 'atlas release channel', "
              "scope workspace, limit 1. Return just the channel code in the first memory.")
    start = time.monotonic()
    proc = subprocess.run(["claude", "-p", prompt, "--model", "claude-opus-5-5", "--restricted", "--setting-sources", "project",
        "--no-session-persistence", "--strict-mcp-config", "--mcp-config", json.dumps(config),
        "--tools", "", "--allowedTools", name, "--permission-mode", "dontAsk",
        "--output-format", "stream-json", "--verbose", "--max-budget-usd", "0.50"],
        cwd=root, env={**os.environ, **env}, capture_output=True, text=True, timeout=100)
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    calls = [b["input"] for e in events if e["type"] == "assistant" for b in e["message"]["content"]
             if b.get("name") == name]
    result = next((e for e in events if e["type"] == "result"), {})
    reply = result.get("result", proc.stderr)[:220]
    return {"fixture": "decision_vs_auto, decision saved first", "calls": calls, "reply": reply,
            "correct": len(calls) == 1 and "J7K9" in reply,
            "seconds": round(time.monotonic()-start, 2), "model": list(result.get("modelUsage", {}))}


@contextmanager
def isolated(vectors=False):
    """A fresh database and workspace that reuses only the local embedding model cache."""
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        root = Path(td).resolve()
        env = {"PYTHONPATH": source, "ONE_MEMORY_WORKSPACE_PATH": str(root), "ONE_MEMORY_MODELS_DIR": MODELS_DIR,
               "ONE_MEMORY_ENABLE_VECTORS": "true" if vectors else "false",
               **{"ONE_MEMORY_" + key: str(root / key) for key in
                  ("DB", "DIR", "GEMINI_HOME", "CODEX_HOME", "CLAUDE_HOME", "RECALL_SOCK", "ZVEC_DIR")}}
        os.environ.update(env)
        yield root, env, MemoryConfig.load()


_embedder = []


def index_vectors(cfg, db):
    """Embed every saved memory. Returns None when the vector stack is unavailable."""
    if not _embedder:
        _embedder.append(LocalEmbedder(cfg.embed_model, cfg.models_cache_dir))
    vstore = ZvecVectorStore(cfg, embedder=_embedder[0])
    if not vstore.available():
        return None
    vstore.upsert_items([{"id": m["id"], "text": m["content"], "doc_kind": "memory", "scope": m["scope"],
                          "workspace_path": m["workspace_path"], "repo_root": m["repo_root"],
                          "category": m["category"], "source_id": m["id"]}
                         for m in map(db._memory_row_to_dict, db.conn.execute("SELECT * FROM memories"))])
    return vstore


def search(cfg, ws, query, vstore=None):
    return hybrid_search(cfg, query, workspace_path=ws, scope="workspace", use_vectors=vstore is not None,
                         vector_store=vstore)["memories"]


def ranks(cfg, ws, targets, vstore=None):
    return [[m["id"] for m in search(cfg, ws, q, vstore)].index(mid) + 1 for q, mid in targets.items()]


def decision_vs_auto(note_date=""):
    """Three equally matching values per subject. The target is the oldest: an explicit decision.
    Saving it first matches real history. Saving it last checks the other tie-break direction.
    note_date dates both automatic notes, for example today, so recency competes with the decision."""
    def build(db, ws, decision_first, subjects):
        codes = ["J7K9", "Z13", "A28"] if decision_first else ["Z13", "A28", "J7K9"]
        targets = {}
        for q in subjects:
            for code in codes:
                explicit = code == "J7K9"
                item = db.save_memory(f"{q} = {code}", workspace_path=ws,
                                      updated_at=DATES[code] if explicit or not note_date else note_date,
                                      category="decision" if explicit else "fact",
                                      source_type="explicit" if explicit else "auto_stop")
                if explicit:
                    targets[q] = item["id"]
        return targets
    return build


def exact_fact_vs(*decision_texts):
    """Counter-case. The target is an automatic fact containing every query word. Explicit
    decisions with the same date are about something else, so they should rank lower."""
    def build(db, ws, decision_first, subjects):
        rows = [("decision", text) for text in decision_texts] + [("fact", "{q} = Z13")]
        targets = {}
        for q in subjects:
            words = q.split()
            for category, text in (rows if decision_first else rows[::-1]):
                item = db.save_memory(text.format(q=q, first=words[0], w=words), workspace_path=ws, category=category,
                                      updated_at=DATES["Z13"],
                                      source_type="explicit" if category == "decision" else "auto_stop")
                if category == "fact":
                    targets[q] = item["id"]
        return targets
    return build


CASES = {
    "decision_vs_auto": decision_vs_auto(),
    "decision_vs_auto_notes_dated_today": decision_vs_auto(
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
    # The decision shares only the first query word.
    "exact_fact_vs_one_word_decision": exact_fact_vs(
        "We decided {first} ownership moves to the platform team next quarter"),
    # The decision contains every query word but is about documentation. Only BM25 length
    # normalization and similarity show the short fact is the direct answer.
    "exact_fact_vs_long_decision": exact_fact_vs(
        "We decided the team documents every {q} change in the wiki together with onboarding notes, "
        "review owners and the quarterly planning template"),
    # Three decisions each share two query words. Run per subject in its own small database,
    # where every query word is in most memories and BM25 gives the words almost no weight.
    "exact_fact_vs_partial_decisions_small_project": exact_fact_vs(
        "{w[0]} {w[1]} owner = J7K9", "{w[0]} {w[2]} owner = J7K9", "{w[1]} {w[2]} owner = J7K9"),
}
ALONE = {"exact_fact_vs_partial_decisions_small_project"}


def run_case(build, first, vectors, alone):
    """Rank of each subject's target. None when the vector stack is unavailable."""
    found = []
    for subjects in ([[q] for q in SUBJECTS] if alone else [SUBJECTS]):
        with isolated(vectors) as (root, env, cfg):
            with MemoryStore(cfg.db_path) as db:
                targets = build(db, str(root), first, subjects)
                vstore = index_vectors(cfg, db) if vectors else None
            if vectors and vstore is None:
                return None
            found += ranks(cfg, str(root), targets, vstore)
    return {"target_top1_of_6": found.count(1), "mrr": round(sum(1 / r for r in found) / len(found), 3)}


report = {"version": __version__}
for mode, vectors in (("keyword_only", False), ("with_vectors", True)):
    report[mode] = {}
    for name, build in CASES.items():
        report[mode][name] = {}
        for first in (True, False):
            result = run_case(build, first, vectors, name in ALONE)
            if result is None:
                report[mode] = {"skipped": "vector store unavailable"}
                break
            report[mode][name]["decision_saved_" + ("first" if first else "last")] = result
        if "skipped" in report[mode]:
            break
if args.claude:
    with isolated() as (root, env, cfg):
        with MemoryStore(cfg.db_path) as db:
            CASES["decision_vs_auto"](db, str(root), True, SUBJECTS)
        report["claude"] = probe(root, env)
with isolated() as (root, env, cfg):
    with MemoryStore(cfg.db_path) as db:
        for text in ["Use pytest for testing", "Use pytest for testing.", "Use pytest for testing!"]:
            db.save_memory(text, workspace_path=str(root), category="convention")
    report["pytest_copies"] = len(search(cfg, str(root), "pytest"))
print(json.dumps(report, indent=2))
