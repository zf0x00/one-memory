"""Reproducible latency, retrieval-quality, warm-socket, and payload-cap benchmark."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(BENCH_DIR))

from _dataset import BENCHMARK_QUERIES, load_isolated_config, seed_corpus

from one_memory.config import MemoryConfig
from one_memory.db import MemoryStore
from one_memory.hooks import _query_warm_recall_socket
from one_memory.importer import import_all_surfaces
from one_memory.mcp_server import MCP_MAX_RESPONSE_CHARS, MemoryMCPServer, RecallSocketServer
from one_memory.search import hybrid_search
from one_memory.vector_store import ZvecVectorStore

HOOK_SH = REPO_ROOT / "plugin" / "scripts" / "hook.sh"
MCP_SH = REPO_ROOT / "plugin" / "scripts" / "mcp-server.sh"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _summarize_ms(samples: list[float]) -> dict[str, float]:
    return {
        "count": len(samples),
        "min_ms": round(min(samples), 2),
        "p50_ms": round(statistics.median(samples), 2),
        "p95_ms": round(_percentile(samples, 95), 2),
        "max_ms": round(max(samples), 2),
        "mean_ms": round(statistics.mean(samples), 2),
    }


def collect_environment(cfg: MemoryConfig) -> dict[str, Any]:
    """Record non-sensitive hardware/runtime metadata for benchmark reproducibility."""
    zvec_ver = "unavailable"
    fastembed_ver = "unavailable"
    try:
        zvec_ver = metadata.version("zvec")
    except metadata.PackageNotFoundError:
        pass
    try:
        fastembed_ver = metadata.version("fastembed")
    except metadata.PackageNotFoundError:
        pass
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "embed_model": cfg.embed_model,
        "zvec_version": zvec_ver,
        "fastembed_version": fastembed_ver,
    }


def benchmark_hooks(real_cfg: MemoryConfig, *, iterations: int = 10, synthetic_only: bool = False) -> dict[str, Any]:
    """Benchmark cold subprocess execution time of SessionStart, PreInvocation, and Stop."""
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        ws = tmp_dir / "workspace"
        ws.mkdir()
        tmp_db = tmp_dir / "memory.sqlite"
        if not synthetic_only and real_cfg.db_path.is_file():
            shutil.copy2(real_cfg.db_path, tmp_db)
            target_ws = str(REPO_ROOT)
        else:
            with MemoryStore(tmp_db) as store:
                store.save_memory(
                    "Integration tests run against real Postgres containers without mocking.",
                    category="convention",
                    scope="workspace",
                    workspace_path=str(ws),
                )
                store.upsert_session(
                    conversation_id="seed-hook-sess",
                    source_app="antigravity",
                    workspace_path=str(ws),
                    title="Seed Session",
                    summary="Goal: benchmark hooks | Outcome: seeded SQLite store",
                    user_goal="Benchmark hooks",
                    key_outcomes="Seeded SQLite store",
                    files_touched=["src/main.py"],
                    transcript_path="",
                    step_count=4,
                    last_indexed_step=3,
                    last_modified_at="2026-12-07T00:00:00Z",
                    created_at="2026-12-07T00:00:00Z",
                )
            target_ws = str(ws)

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp_dir),
            "ONE_MEMORY_GEMINI_HOME": str(tmp_dir / ".gemini"),
            "ONE_MEMORY_DB": str(tmp_db),
            "ONE_MEMORY_LOG": str(tmp_dir / "worker.log"),
            "ONE_MEMORY_RECALL_SOCK": str(tmp_dir / "no_recall.sock"),
            "ONE_MEMORY_ENABLE_VECTORS": "false",
        }

        session_start_times: list[float] = []
        pre_first_times: list[float] = []
        pre_dedup_times: list[float] = []
        stop_times: list[float] = []

        for idx in range(iterations):
            conv_id = f"bench-conv-{idx}"
            p_start = json.dumps(
                {
                    "conversationId": conv_id,
                    "workspacePaths": [target_ws],
                    "cwd": target_ws,
                    "hookEventName": "SessionStart",
                }
            )
            t0 = time.perf_counter()
            subprocess.run([str(HOOK_SH), "SessionStart"], input=p_start, text=True, capture_output=True, env=env, check=True)
            session_start_times.append((time.perf_counter() - t0) * 1000.0)

            p_pre = json.dumps(
                {
                    "conversationId": conv_id,
                    "workspacePaths": [target_ws],
                    "cwd": target_ws,
                    "invocationNum": 1,
                    "lastUserInput": f"How does Postgres container testing work #{idx}?",
                    "hookEventName": "PreInvocation",
                }
            )
            t0 = time.perf_counter()
            subprocess.run([str(HOOK_SH), "PreInvocation"], input=p_pre, text=True, capture_output=True, env=env, check=True)
            pre_first_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            subprocess.run([str(HOOK_SH), "PreInvocation"], input=p_pre, text=True, capture_output=True, env=env, check=True)
            pre_dedup_times.append((time.perf_counter() - t0) * 1000.0)

            p_stop = json.dumps(
                {
                    "conversationId": conv_id,
                    "workspacePaths": [target_ws],
                    "transcriptPath": "",
                    "terminationReason": "NO_TOOL_CALL",
                    "hookEventName": "Stop",
                }
            )
            t0 = time.perf_counter()
            subprocess.run([str(HOOK_SH), "Stop"], input=p_stop, text=True, capture_output=True, env=env, check=True)
            stop_times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "SessionStart": _summarize_ms(session_start_times),
        "PreInvocation_first": _summarize_ms(pre_first_times),
        "PreInvocation_loop_dedup": _summarize_ms(pre_dedup_times),
        "Stop": _summarize_ms(stop_times),
    }


def _score_mode(bucket: dict[str, Any], ranked_keys: list[str], expected: str, kind: str) -> None:
    if "other_repo_noise" in ranked_keys:
        bucket["bleed"] += 1
    if ranked_keys and ranked_keys[0] == expected:
        bucket["r1"] += 1
        if kind == "exact":
            bucket["exact_r1"] += 1
        else:
            bucket["para_r1"] += 1
    if expected in ranked_keys[:3]:
        bucket["r3"] += 1
    if expected in ranked_keys:
        bucket["mrr"] += 1.0 / (ranked_keys.index(expected) + 1)


def benchmark_quality_and_search(real_cfg: MemoryConfig) -> dict[str, Any]:
    """Compare FTS5-only, Zvec-only, and Hybrid RRF across exact & paraphrase queries."""
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        ws_main = tmp_dir / "workspace_main"
        ws_other = tmp_dir / "workspace_other"
        ws_main.mkdir()
        ws_other.mkdir()

        cfg = load_isolated_config(tmp_dir, real_cfg.models_cache_dir)
        t_embed_start = time.perf_counter()
        vstore, id_to_key = seed_corpus(cfg, ws_main, ws_other)
        embed_upsert_ms = (time.perf_counter() - t_embed_start) * 1000.0
        if not vstore.available():
            return {"skipped": True, "reason": "vector store unavailable"}

        _ = vstore.embedder.embed_query("warmup")

        modes = ("fts5", "zvec", "hybrid")
        metrics: dict[str, dict[str, Any]] = {
            m: {"r1": 0, "r3": 0, "mrr": 0.0, "exact_r1": 0, "para_r1": 0, "lat_ms": [], "bleed": 0}
            for m in modes
        }

        with MemoryStore(cfg.db_path) as store:
            for q in BENCHMARK_QUERIES:
                q_text = q["query"]
                expected = q["expected"]

                t0 = time.perf_counter()
                fts_res = store.search(q_text, workspace_path=str(ws_main), scope="all", limit=5)
                metrics["fts5"]["lat_ms"].append((time.perf_counter() - t0) * 1000.0)
                _score_mode(metrics["fts5"], [id_to_key.get(m["id"], "") for m in fts_res["memories"]], expected, q["kind"])

                t0 = time.perf_counter()
                vec_res = vstore.search(q_text, workspace_path=str(ws_main), scope="all", topk=5)
                metrics["zvec"]["lat_ms"].append((time.perf_counter() - t0) * 1000.0)
                _score_mode(metrics["zvec"], [id_to_key.get(h["id"], "") for h in vec_res], expected, q["kind"])

                t0 = time.perf_counter()
                hyb_res = hybrid_search(
                    cfg, q_text, workspace_path=str(ws_main), scope="all", limit=5, vector_store=vstore
                )["memories"]
                metrics["hybrid"]["lat_ms"].append((time.perf_counter() - t0) * 1000.0)
                _score_mode(metrics["hybrid"], [id_to_key.get(m["id"], "") for m in hyb_res], expected, q["kind"])

        total_q = len(BENCHMARK_QUERIES)
        exact_n = sum(1 for q in BENCHMARK_QUERIES if q["kind"] == "exact")
        para_n = sum(1 for q in BENCHMARK_QUERIES if q["kind"] == "paraphrase")
        summary: dict[str, Any] = {
            "embed_and_upsert_10_docs_ms": round(embed_upsert_ms, 2),
            "query_count": total_q,
            "modes": {},
        }
        for mode, m in metrics.items():
            summary["modes"][mode] = {
                "recall_at_1": round(m["r1"] / total_q, 3),
                "recall_at_3": round(m["r3"] / total_q, 3),
                "exact_recall_at_1": round(m["exact_r1"] / exact_n, 3),
                "paraphrase_recall_at_1": round(m["para_r1"] / para_n, 3),
                "mrr": round(m["mrr"] / total_q, 3),
                "cross_workspace_bleed": m["bleed"],
                "latency": _summarize_ms(m["lat_ms"]),
            }
        return summary


def benchmark_mcp_cold_vs_warm(real_cfg: MemoryConfig, *, synthetic_only: bool = False) -> dict[str, Any]:
    """Measure end-to-end MCP stdio startup + hybrid search latency (real or seeded)."""
    use_real = (
        not synthetic_only
        and real_cfg.db_path.is_file()
        and real_cfg.zvec_dir.is_dir()
        and any(real_cfg.zvec_dir.glob("manifest.*"))
    )
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        if use_real:
            cfg = real_cfg
            target_ws = str(REPO_ROOT)
            dataset_mode = "local_history"
            queries = [
                "modifying dmg vs MCP server",
                "local MTEB embedding models without Ollama",
                "why did PreInvocation inject noisy facts earlier?",
            ]
        else:
            ws_main = tmp_dir / "ws_main"
            ws_other = tmp_dir / "ws_other"
            ws_main.mkdir()
            ws_other.mkdir()
            cfg = load_isolated_config(tmp_dir, real_cfg.models_cache_dir)
            vstore, _ = seed_corpus(cfg, ws_main, ws_other)
            if not vstore.available():
                return {"skipped": True, "reason": "vector store unavailable"}
            target_ws = str(ws_main)
            dataset_mode = "synthetic_seeded"
            queries = [
                "why did users get logged out unexpectedly before session ended?",
                "how should we test SQL queries without faking database calls?",
                "prevent concurrent write corruption across parallel processes",
            ]

        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            *[
                {
                    "jsonrpc": "2.0",
                    "id": i + 2,
                    "method": "tools/call",
                    "params": {"name": "memory_search", "arguments": {"query": q, "workspace_path": target_ws}},
                }
                for i, q in enumerate(queries)
            ],
        ]

        env = os.environ.copy()
        env["ONE_MEMORY_WORKSPACE_PATH"] = ""
        env["ANTIGRAVITY_CONVERSATION_ID"] = ""
        env["ONE_MEMORY_ENABLE_VECTORS"] = "true"
        env["ONE_MEMORY_DB"] = str(cfg.db_path)
        env["ONE_MEMORY_ZVEC_DIR"] = str(cfg.zvec_dir)
        env["ONE_MEMORY_MODELS_DIR"] = str(real_cfg.models_cache_dir)
        env["ONE_MEMORY_RECALL_SOCK"] = str(tmp_dir / "bench_mcp.sock")

        proc = subprocess.Popen(
            [str(MCP_SH)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        assert proc.stdin and proc.stdout

        timings: dict[str, Any] = {"dataset": dataset_mode}
        t_start = time.perf_counter()
        proc.stdin.write(json.dumps(requests[0]) + "\n")
        proc.stdin.flush()
        _ = json.loads(proc.stdout.readline())
        timings["mcp_initialize_cold_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)

        proc.stdin.write(json.dumps(requests[1]) + "\n")
        proc.stdin.flush()

        search_times: list[float] = []
        for req in requests[2:]:
            t0 = time.perf_counter()
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline())
            assert not resp["result"]["isError"]
            payload = json.loads(resp["result"]["content"][0]["text"])
            assert payload["vector_search_used"] is True
            assert len(resp["result"]["content"][0]["text"]) <= MCP_MAX_RESPONSE_CHARS
            search_times.append((time.perf_counter() - t0) * 1000.0)

        proc.stdin.close()
        proc.wait(timeout=5)
        timings["first_search_with_onnx_load_ms"] = round(search_times[0], 2)
        timings["warm_hybrid_searches_ms"] = [round(x, 2) for x in search_times[1:]]
        return timings


def benchmark_warm_socket_and_budget(real_cfg: MemoryConfig, *, iterations: int = 10) -> dict[str, Any]:
    """Benchmark warm RecallSocketServer semantic recall and verify 7,500-char MCP payload caps."""
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        ws_main = tmp_dir / "ws_main"
        ws_other = tmp_dir / "ws_other"
        ws_main.mkdir()
        ws_other.mkdir()

        cfg = load_isolated_config(tmp_dir, real_cfg.models_cache_dir)
        vstore, _ = seed_corpus(cfg, ws_main, ws_other)
        if not vstore.available():
            return {"skipped": True, "reason": "vector store unavailable"}

        # Populate an oversized session to verify hard MCP payload caps
        with MemoryStore(cfg.db_path) as store:
            for s_idx in range(8):
                store.upsert_session(
                    conversation_id=f"heavy-sess-{s_idx}",
                    source_app="antigravity",
                    workspace_path=str(ws_main),
                    title=f"Heavy Session {s_idx}",
                    summary="Goal: refactor auth & billing " + ("details " * 80),
                    user_goal="Refactor auth & billing",
                    key_outcomes="Done",
                    files_touched=[f"src/module_{k}.ts" for k in range(20)],
                    transcript_path="",
                    step_count=40,
                    last_indexed_step=39,
                    last_modified_at=f"2026-12-07T00:{s_idx:02d}:00Z",
                    created_at="2026-12-07T00:00:00Z",
                )
            store.insert_turns(
                "heavy-sess-0",
                str(ws_main),
                [
                    {
                        "step_index": idx,
                        "role": "assistant" if idx % 2 else "user",
                        "content": f"Turn {idx} deep architecture trace: " + ("xyz " * 400),
                        "files": [f"src/file_{idx}.ts"],
                        "created_at": f"2026-12-07T00:00:{idx % 60:02d}Z",
                    }
                    for idx in range(30)
                ],
            )

        server = MemoryMCPServer(cfg)
        server._vector_store = vstore
        _ = vstore.embedder.embed_query("warmup")
        sock_srv = RecallSocketServer(server, cfg.recall_socket_path)
        assert sock_srv.start()

        socket_times: list[float] = []
        hook_warm_times: list[float] = []
        try:
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(tmp_dir),
                "ONE_MEMORY_GEMINI_HOME": str(tmp_dir / ".gemini"),
                "ONE_MEMORY_DB": str(cfg.db_path),
                "ONE_MEMORY_ZVEC_DIR": str(cfg.zvec_dir),
                "ONE_MEMORY_MODELS_DIR": str(real_cfg.models_cache_dir),
                "ONE_MEMORY_RECALL_SOCK": str(cfg.recall_socket_path),
                "ONE_MEMORY_ENABLE_VECTORS": "true",
            }
            for idx in range(iterations):
                t0 = time.perf_counter()
                res = _query_warm_recall_socket(
                    cfg,
                    query="why did users get logged out before session expiry?",
                    workspace_path=str(ws_main),
                    exclude_conversation_id="",
                    limit=5,
                )
                socket_times.append((time.perf_counter() - t0) * 1000.0)
                assert res and res.get("vector_search_used") is True

                payload = json.dumps(
                    {
                        "conversationId": f"warm-hook-{idx}",
                        "workspacePaths": [str(ws_main)],
                        "lastUserInput": f"why did users get logged out before session expiry #{idx}?",
                        "hookEventName": "PreInvocation",
                    }
                )
                t0 = time.perf_counter()
                subprocess.run([str(HOOK_SH), "PreInvocation"], input=payload, text=True, capture_output=True, env=env, check=True)
                hook_warm_times.append((time.perf_counter() - t0) * 1000.0)

            payload_sizes: dict[str, int] = {}
            for name, arguments in (
                ("memory_list", {"workspace_path": str(ws_main), "limit": 50}),
                ("memory_search", {"query": "architecture auth billing", "workspace_path": str(ws_main), "limit": 30}),
                ("memory_session_detail", {"conversation_id": "heavy-sess-0", "limit": 100}),
            ):
                resp = server.handle_request(
                    {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
                )
                raw_text = resp["result"]["content"][0]["text"]
                assert len(raw_text) <= MCP_MAX_RESPONSE_CHARS
                payload_sizes[name] = len(raw_text)
        finally:
            sock_srv.close()

        return {
            "direct_recall_socket": _summarize_ms(socket_times),
            "preinvocation_hook_via_warm_socket": _summarize_ms(hook_warm_times),
            "mcp_response_cap_chars": MCP_MAX_RESPONSE_CHARS,
            "worst_case_payload_chars": payload_sizes,
        }


def disk_footprint_mb(cfg: MemoryConfig) -> dict[str, float]:
    def _size_bytes(path: Path) -> int:
        if path.is_file():
            return path.stat().st_size
        if path.is_dir():
            return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        return 0

    return {
        "sqlite_mb": round(_size_bytes(cfg.db_path) / (1024 * 1024), 2),
        "zvec_index_mb": round(_size_bytes(cfg.zvec_dir) / (1024 * 1024), 2),
        "onnx_model_cache_mb": round(_size_bytes(cfg.models_cache_dir) / (1024 * 1024), 2),
    }


def benchmark_full_import_fts(real_cfg: MemoryConfig, *, synthetic_only: bool = False) -> dict[str, Any]:
    """Benchmark full retroactive FTS5 import across local Antigravity transcripts if present."""
    if synthetic_only or not real_cfg.surface_dirs():
        return {"skipped": True, "reason": "synthetic_only or no local Antigravity transcripts"}

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        bench_cfg = load_isolated_config(
            tmp_dir,
            real_cfg.models_cache_dir,
            overrides={
                "ONE_MEMORY_GEMINI_HOME": str(real_cfg.gemini_home),
                "ONE_MEMORY_DB": str(tmp_dir / "bench_import.sqlite"),
                "ONE_MEMORY_ENABLE_VECTORS": "false",
            },
        )
        t0 = time.perf_counter()
        report = import_all_surfaces(bench_cfg, sync_vectors=False)
        elapsed_s = time.perf_counter() - t0
        with MemoryStore(bench_cfg.db_path) as store:
            stats = store.stats()
        return {
            "elapsed_seconds": round(elapsed_s, 3),
            "sessions": stats["total_sessions"],
            "turns": stats["total_turns"],
            "memories_extracted": stats["total_active_memories"],
            "sessions_per_sec": round(stats["total_sessions"] / max(elapsed_s, 0.001), 1),
            "turns_per_sec": round(stats["total_turns"] / max(elapsed_s, 0.001), 1),
            "raw_import_events": report["sessions_indexed"],
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproducible benchmark suite for OneMemory (one-memory).")
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Run fully isolated synthetic benchmarks without reading local ~/.gemini history.",
    )
    parser.add_argument("--iterations", type=int, default=10, help="Hook & warm-socket iterations (default: 10).")
    parser.add_argument("--json-out", default="", help="Optional path to write JSON benchmark report.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    real_cfg = MemoryConfig.load()
    results = {
        "environment": collect_environment(real_cfg),
        "disk_footprint_mb": {} if args.synthetic_only else disk_footprint_mb(real_cfg),
        "hook_latency": benchmark_hooks(real_cfg, iterations=args.iterations, synthetic_only=args.synthetic_only),
        "warm_socket_and_budget": benchmark_warm_socket_and_budget(real_cfg, iterations=args.iterations),
        "full_import_fts5": benchmark_full_import_fts(real_cfg, synthetic_only=args.synthetic_only),
        "mcp_stdio_cold_vs_warm": benchmark_mcp_cold_vs_warm(real_cfg, synthetic_only=args.synthetic_only),
        "retrieval_quality_and_speed": benchmark_quality_and_search(real_cfg),
    }
    encoded = json.dumps(results, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
