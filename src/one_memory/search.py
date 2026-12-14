"""Shared hybrid retrieval combining SQLite FTS5 BM25 and zvec cosine similarity."""

from __future__ import annotations

import json
from typing import Any, Optional

from .config import MemoryConfig, find_git_root, normalize_workspace_path, workspace_family_match
from .db import MemoryStore, recency_boost
from .quality import file_match, tie_breakers, visible_memories
from .transcript import indexed_chunks
from .vector_store import ZvecVectorStore

_RRF_K = 60.0
# Memory relevance runs from 0 to 1. With semantic hits it mixes lexical evidence
# (share of query words matched, scaled by BM25 relative to the best keyword hit)
# with cosine similarity. Keyword-only search uses lexical evidence alone.
_LEXICAL_WEIGHT = 0.3


def hybrid_search(
    config: MemoryConfig,
    query: str,
    *,
    workspace_path: str = "",
    scope: str = "all",
    category: str = "",
    exclude_conversation_id: str = "",
    limit: int = 8,
    use_vectors: bool = True,
    vector_store: Optional[ZvecVectorStore] = None,
    memory_pass: bool = True,
) -> dict[str, Any]:
    """Run FTS5 keyword search and zvec semantic vector search fused via RRF.

    memory_pass also ranks memories by meaning on their own, so conversation turns
    cannot crowd them out. A caller whose relevance gate reads vector_similarity and
    rrf_score, as the prompt hook does, turns it off: such a gate never admits those
    hits, and they would take the slots of memories it can admit.
    """
    norm_ws = normalize_workspace_path(workspace_path)
    repo_root = find_git_root(norm_ws) if norm_ws else ""

    def in_workspace(row: Any) -> bool:
        # The SQLite record is authoritative if old vector metadata is stale.
        if scope == "global":
            return False
        if not norm_ws:
            return scope != "workspace"
        return bool(workspace_family_match(row["workspace_path"], norm_ws, row["repo_root"], repo_root))

    with MemoryStore(config.db_path) as store:
        fts_res = store.search(
            query,
            workspace_path=norm_ws,
            scope=scope,
            category=category,
            exclude_conversation_id=exclude_conversation_id,
            limit=max(limit * 2, 10),
        )

        vec_hits: list[dict[str, Any]] = []
        vector_used = False
        if use_vectors and query.strip() and (scope != "workspace" or norm_ws):
            vstore = vector_store or ZvecVectorStore(config)
            if vstore.available():
                try:
                    vec_hits = vstore.search(
                        query,
                        workspace_path=norm_ws,
                        repo_root=repo_root,
                        scope=scope,
                        category=category,
                        topk=max(limit * 2, 12),
                        memory_topk=max(limit * 2, 12) if memory_pass else 0,
                        score_ids=[item["id"] for item in fts_res["memories"]],
                    )
                    vector_used = True
                except Exception:
                    vec_hits = []

        mem_map: dict[str, dict[str, Any]] = {}
        mem_scores: dict[str, float] = {}
        sess_map: dict[str, dict[str, Any]] = {}
        sess_scores: dict[str, float] = {}
        turn_map: dict[str, dict[str, Any]] = {}
        turn_scores: dict[str, float] = {}

        for rank, item in enumerate(fts_res["memories"], start=1):
            mid = item["id"]
            mem_map[mid] = item
            mem_scores[mid] = mem_scores.get(mid, 0.0) + (1.0 / (_RRF_K + rank))

        for rank, item in enumerate(fts_res["sessions"], start=1):
            cid = item["conversation_id"]
            sess_map[cid] = item
            sess_scores[cid] = sess_scores.get(cid, 0.0) + (1.0 / (_RRF_K + rank))

        for rank, item in enumerate(fts_res["turns"], start=1):
            tid = f"{item['conversation_id']}:{item['step_index']}"
            turn_map[tid] = item
            turn_scores[tid] = turn_scores.get(tid, 0.0) + (1.0 / (_RRF_K + rank))

        def eligible_memory(mid: str) -> Optional[dict[str, Any]]:
            row = store.conn.execute(
                "SELECT * FROM memories WHERE id = ? AND status = 'active'", (mid,)
            ).fetchone()
            if not row or (category and row["category"] != category):
                return None
            if row["scope"] == "workspace" and not in_workspace(row):
                return None
            if row["scope"] == "global" and scope == "workspace":
                return None
            return store._memory_row_to_dict(row)

        vec_mem_rank = 0
        vec_sess_rank = 0
        vec_turn_rank = 0
        # Conversation turns can fill every mixed vector result, so memories are also
        # ranked on their own (memory_pass), and keyword hits found in neither list are
        # scored on request (scored_only). Both carry their exact similarity as
        # scored_similarity. It orders memories but stays apart from vector_similarity
        # and rrf_score, which the prompt hook's relevance gate reads: that gate was
        # tuned on memories that beat the turns, and most of a project's nearest
        # memories clear its similarity threshold whatever the request. A keyword hit
        # still missing has no vector yet; it is no more similar than the lowest mixed
        # result.
        vec_floor = min((float(hit["similarity"]) for hit in vec_hits
                         if not hit.get("scored_only") and not hit.get("memory_pass")), default=0.0)
        for hit in vec_hits:
            kind = hit["doc_kind"]
            sim = float(hit["similarity"])
            if hit.get("scored_only") or hit.get("memory_pass"):
                mid = hit["id"]
                if kind == "memory" and mid not in mem_map and hit.get("memory_pass") and sim >= 0.2:
                    found = eligible_memory(mid)
                    if found:
                        mem_map[mid] = found
                if kind == "memory" and mid in mem_map:
                    mem_map[mid]["scored_similarity"] = sim
                continue
            if sim < 0.2:
                continue
            if kind == "memory":
                mid = hit["id"]
                if mid not in mem_map:
                    found = eligible_memory(mid)
                    if not found:
                        continue
                    mem_map[mid] = found
                vec_mem_rank += 1
                # Fused ranks feed only rrf_score, which recall hooks use as a relevance gate.
                mem_scores[mid] = mem_scores.get(mid, 0.0) + (1.0 / (_RRF_K + vec_mem_rank)) + (sim * 0.01)
                mem_map[mid]["vector_similarity"] = sim
            elif kind == "session":
                cid = hit["source_id"]
                if exclude_conversation_id and cid == exclude_conversation_id:
                    continue
                if cid not in sess_map:
                    sess = store.get_session(cid)
                    if not sess or not in_workspace(sess):
                        continue
                    sess_map[cid] = sess
                vec_sess_rank += 1
                is_sub = sess_map[cid].get("nesting_depth", 0) > 0 or bool(
                    sess_map[cid].get("parent_conversation_id")
                )
                sub_adj = -0.004 if is_sub else 0.0
                recency = recency_boost(
                    sess_map[cid].get("last_modified_at", ""), config.recency_half_life_days
                )
                sess_scores[cid] = (
                    sess_scores.get(cid, 0.0)
                    + (1.0 / (_RRF_K + vec_sess_rank))
                    + (sim * 0.01)
                    + (recency * 0.005)
                    + sub_adj
                )
                sess_map[cid]["vector_similarity"] = sim
            elif kind == "turn":
                parts = hit["id"].removeprefix("turn:").rsplit(":", 2)
                if len(parts) != 3 or not parts[1].isdigit() or not parts[2].isdigit():
                    continue
                cid, step_str, chunk_str = parts
                if exclude_conversation_id and cid == exclude_conversation_id:
                    continue
                tid = f"{cid}:{step_str}"
                if tid not in turn_map:
                    row = store.conn.execute(
                        "SELECT t.*, s.title AS session_title FROM turns t "
                        "LEFT JOIN sessions s ON s.conversation_id = t.conversation_id "
                        "WHERE t.conversation_id = ? AND t.step_index = ?",
                        (cid, int(step_str)),
                    ).fetchone()
                    if not row or not in_workspace(row):
                        continue
                    chunks = indexed_chunks(row["content"])
                    if int(chunk_str) >= len(chunks):
                        continue
                    turn_map[tid] = {
                        "conversation_id": row["conversation_id"],
                        "session_title": row["session_title"] or "",
                        "step_index": int(row["step_index"]),
                        "role": row["role"],
                        "workspace_path": row["workspace_path"],
                        "snippet": chunks[int(chunk_str)][:500],
                        "files": json.loads(row["files_json"] or "[]"),
                        "created_at": row["created_at"],
                    }
                if sim > turn_map[tid].get("vector_similarity", 0.0):
                    vec_turn_rank += 1
                    recency = recency_boost(
                        turn_map[tid].get("created_at", ""), config.recency_half_life_days
                    )
                    turn_scores[tid] = max(
                        turn_scores.get(tid, 0.0),
                        (1.0 / (_RRF_K + vec_turn_rank)) + (sim * 0.01) + (recency * 0.005),
                    )
                    turn_map[tid]["vector_similarity"] = sim

    # Reciprocal ranks discard how much better one match is than the next: neighbouring
    # places differ by about 0.00026 whatever the gap in BM25 or similarity. Memories are
    # therefore ordered by relevance on a 0..1 scale, and standing preferences (feedback,
    # source, category, project, recency) are added once, bounded by quality.TIE_BAND.
    max_bm25 = max((item.get("bm25", 0.0) for item in mem_map.values() if "score" in item), default=0.0)
    semantic = any("vector_similarity" in item or "scored_similarity" in item for item in mem_map.values())
    for mid, item in mem_map.items():
        lexical = 0.0
        if "score" in item:
            strength = item.get("bm25", 0.0) / max_bm25 if max_bm25 > 0 else 1.0
            lexical = item.get("coverage", 1.0 if item.get("all_terms_matched") else 0.0) * strength
        if semantic:
            relevance = {"lexical": _LEXICAL_WEIGHT * lexical,
                         "semantic": (1 - _LEXICAL_WEIGHT) * item.get(
                             "vector_similarity", item.get("scored_similarity", vec_floor))}
        else:
            relevance = {"lexical": lexical}
        factors = {key: round(value, 6) for key, value in relevance.items()}
        factors["file"] = file_match(item, query)
        factors.update(tie_breakers(
            item,
            in_project=bool(norm_ws) and item["workspace_path"] == norm_ws,
            recency=recency_boost(item.get("updated_at", ""), config.recency_half_life_days),
        ))
        item["ranking"] = factors
        item["rank_score"] = round(sum(factors.values()), 6)
    ranked = sorted(mem_map.values(), key=lambda x: x["rank_score"], reverse=True)
    memories = visible_memories(ranked)[:limit]
    for item in memories:
        item["rrf_score"] = round(mem_scores.get(item["id"], 0.0), 5)

    sessions = sorted(
        sess_map.values(),
        key=lambda x: sess_scores.get(x["conversation_id"], 0.0),
        reverse=True,
    )[: min(limit, 6)]
    for item in sessions:
        item["rrf_score"] = round(sess_scores.get(item["conversation_id"], 0.0), 5)

    turns = sorted(
        turn_map.values(),
        key=lambda x: turn_scores.get(f"{x['conversation_id']}:{x['step_index']}", 0.0),
        reverse=True,
    )[:limit]
    for item in turns:
        tid = f"{item['conversation_id']}:{item['step_index']}"
        item["rrf_score"] = round(turn_scores.get(tid, 0.0), 5)

    return {
        "query": query,
        "workspace_path": norm_ws,
        "vector_search_used": vector_used,
        "memories": memories,
        "sessions": sessions,
        "turns": turns,
    }
