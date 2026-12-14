"""Exercise project recall under contention, small budgets and unavailable vectors."""

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from one_memory import __version__
from one_memory.config import MemoryConfig
from one_memory.db import MemoryStore
from one_memory.extractor import extract_memories
from one_memory.hooks import handle_pre_invocation, handle_session_start
from one_memory.search import hybrid_search


def run(root: Path) -> dict:
    config = replace(
        MemoryConfig.load(), db_path=root / "benchmark.sqlite", gemini_home=root / "gemini",
        claude_home=root / "claude", codex_home=root / "codex", enable_vectors=False,
        recall_socket_path=root / "off.sock", startup_memory_limit=8, startup_char_budget=2400,
    )
    ws, other = str(root / "local"), str(root / "elsewhere")
    report = {"version": __version__}
    with MemoryStore(config.db_path) as db:
        for index in range(100):
            db.save_memory(f"shardtoken {index}", workspace_path=other)
        for index in range(12):
            db.save_memory(f"shardtoken detailed local project knowledge entry number {index}", workspace_path=ws)
        hits = db.search("shardtoken", workspace_path=ws, scope="workspace", limit=12)["memories"]
        report["local_hits_of_12"] = sum(m["workspace_path"] == ws for m in hits)
        report["foreign_hits"] = sum(m["workspace_path"] != ws for m in hits)
        report["unscoped_workspace_hits"] = len(db.search("shardtoken", scope="workspace")["memories"])

        for index in range(8):
            db.save_memory(f"Fact {index} " + "context " * 22, workspace_path=ws, confidence=1.0,
                           updated_at="2030-01-01T00:00:00Z")
        db.upsert_session(
            conversation_id="previous", source_app="codex", workspace_path=ws,
            title="Previous work", summary="Previous work", user_goal="Finish setup", key_outcomes="Done",
            files_touched=[], transcript_path="", step_count=1, last_indexed_step=0,
            last_modified_at="2026-12-01T00:00:00Z", created_at="2026-12-01T00:00:00Z",
        )
        db.insert_turns("previous", ws, [
            {"step_index": 0, "role": "user", "content": "intro " * 300 + "tailtoken at the end"}
        ])
        snippet = db.search("tailtoken", workspace_path=ws)["turns"][0]["snippet"]
        report["matching_passage_visible"] = "tailtoken" in snippet[:220]
        db.save_memory("uniqueevent456 important project process", workspace_path=other)
        for cmd in ["pytest tests", f"pytest {ws}/tests"]:
            db.save_memory(f"Project verification command observed: `{cmd}`",
                           source_type="auto_stop", workspace_path=ws)
        report["command_copies"] = len(db.search("pytest", workspace_path=ws)["memories"])

    start = handle_session_start({"session_id": "new", "cwd": ws}, config, harness="codex", spawn_workers=False)
    block = start["hookSpecificOutput"]["additionalContext"]
    with MemoryStore(config.db_path) as db:
        ids = [x for x in db.get_hook_state("new")["injected_ids"] if x.startswith("mem_")]
        report["visible_facts"] = sum(key in block for key in ids)
        report["falsely_marked_seen"] = sum(key not in block for key in ids)

    prompt = "uniqueevent456 important"
    keyword = hybrid_search(config, prompt, workspace_path=other, scope="workspace", use_vectors=False)
    with patch("one_memory.hooks._query_warm_recall_socket", return_value=keyword):
        result = handle_pre_invocation({"session_id": "followup", "cwd": other, "prompt": prompt},
                                       config, harness="codex")
    report["keyword_only_recall"] = "uniqueevent456" in str(result)

    examples = [
        "> `Always use port 4321 for staging previews.`",
        "Chat 1: `Remember that we always use test accounts.`",
        "| benchmark | Root cause was stale cache state. |",
        "Example: We decided to switch to another platform.",
        "For this demo only, always use a fake client.",
        "I recommend you always use the sample configuration.",
    ]
    facts = [
        ("user", "Remember that all workers must share the SQLite store."),
        ("assistant", "Root cause was an expired cookie, fixed by refreshing before expiry."),
        ("user", "We decided to keep the search index local."),
    ]
    report["false_facts_of_6"] = sum(bool(extract_memories([{"role": "assistant", "content": ex}]))
                                      for ex in examples)
    report["true_facts_of_3"] = sum(bool(extract_memories([{"role": role, "content": text}]))
                                    for role, text in facts)
    return report


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        print(json.dumps(run(Path(td).resolve()), indent=2))
