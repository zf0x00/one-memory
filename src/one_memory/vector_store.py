"""In-process semantic vector index backed by alibaba/zvec and local embedders."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from .config import MemoryConfig, normalize_workspace_path

_ZVEC_INITIALIZED = False
_ZVEC_SCHEMA_VERSION = 3
# zvec stores every flush as new segment files, about two a write, and merges them
# only in optimize(). Opening the collection costs about 0.8 ms a write's worth: an
# index after 1,100 hook writes took 0.9 s to open for a 2 ms query. Writers merge
# once this many segment files have piled up since the last merge (about 32 writes,
# keeping the open near 30 ms), and the merge takes about a second at 48k vectors.
_COMPACT_AFTER_SEGMENT_FILES = 64
_QWEN3_INSTRUCT = (
    "Instruct: Given a software engineering workspace search query, retrieve relevant "
    "past chat summaries, architectural decisions, bug fixes, and code context.\nQuery: "
)


def _path_key(value: str) -> str:
    """Return an ASCII hex digest for exact scalar matching in zvec."""
    norm = normalize_workspace_path(value)
    if not norm:
        return ""
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _path_tree_key(value: str) -> str:
    """Encode every path prefix as fixed hex segments for safe LIKE prefix matching."""
    norm = normalize_workspace_path(value)
    if not norm or norm == "/":
        return ""
    parts = [p for p in norm.split("/") if p]
    accum = ""
    segments: list[str] = []
    for part in parts:
        accum += "/" + part
        segments.append(hashlib.sha256(accum.encode("utf-8")).hexdigest()[:10])
    return "/" + "/".join(segments)


def _sql_quote(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _exact_query(zvec: Any, vector: list[float]) -> Any:
    """Scan every vector, as unmerged segments always were.

    optimize() also builds the HNSW graph, which would make merged results
    approximate. A filtered scan of 48k vectors takes about 0.2 ms.
    """
    return zvec.Query(field_name="embedding", vector=vector, param=zvec.HnswQueryParam(is_linear=True))


def _cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def _truncate_and_normalize(vec: Any, target_dim: int = 0) -> list[float]:
    raw = [float(x) for x in vec]
    if target_dim > 0 and target_dim < len(raw):
        raw = raw[:target_dim]
    norm = math.sqrt(sum(x * x for x in raw))
    if norm > 0.0:
        return [x / norm for x in raw]
    return raw


class LocalEmbedder:
    """Lazy-loaded local ONNX embedder via fastembed (no Ollama or PyTorch required)."""

    def __init__(
        self,
        model_name: str,
        cache_dir: Path,
        *,
        target_dim: int = 0,
        providers: tuple[str, ...] = (),
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.target_dim = target_dim
        self.providers = providers
        self._model: Any = None
        self._dim: Optional[int] = None

    @staticmethod
    def is_supported() -> bool:
        try:
            import fastembed  # noqa: F401
            return True
        except ImportError:
            return False

    def _get_model(self) -> Any:
        if self._model is None:
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            from fastembed import TextEmbedding

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            kwargs: dict[str, Any] = {
                "model_name": self.model_name,
                "cache_dir": str(self.cache_dir),
            }
            if self.providers:
                kwargs["providers"] = list(self.providers)
            self._model = TextEmbedding(**kwargs)
        return self._model

    def dimension(self) -> int:
        if self._dim is None:
            if self.target_dim > 0:
                self._dim = self.target_dim
            else:
                from fastembed import TextEmbedding

                for entry in TextEmbedding.list_supported_models():
                    if entry.get("model") == self.model_name and entry.get("dim"):
                        self._dim = int(entry["dim"])
                        break
                if self._dim is None:
                    self._dim = len(self.embed_query("dimension probe"))
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = list(model.passage_embed(texts))
        return [_truncate_and_normalize(vec, self.target_dim) for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        vectors = list(model.query_embed([query]))
        return _truncate_and_normalize(vectors[0], self.target_dim)


class MLXEmbedder:
    """Optional Apple Silicon MLX embedder (e.g. mlx-community/Qwen3-Embedding-0.6B-mxfp8)."""

    def __init__(self, model_name: str, *, target_dim: int = 0) -> None:
        self.model_name = model_name
        self.target_dim = target_dim
        self._model: Any = None
        self._tokenizer: Any = None

    @staticmethod
    def is_supported() -> bool:
        try:
            import mlx_embeddings  # noqa: F401
            return True
        except ImportError:
            return False

    def _load(self) -> tuple[Any, Any]:
        if self._model is None:
            from mlx_embeddings.utils import load

            self._model, self._tokenizer = load(self.model_name)
        return self._model, self._tokenizer

    def _encode_batch(self, texts: list[str]) -> list[list[float]]:
        import mlx.core as mx
        from mlx_embeddings.utils import generate

        model, tokenizer = self._load()
        out = generate(model, tokenizer, texts=texts)
        embeds = getattr(out, "text_embeds", None)
        if embeds is None:
            embeds = out
        mx.eval(embeds)
        return [_truncate_and_normalize(vec, self.target_dim) for vec in embeds.tolist()]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._encode_batch(texts)

    def embed_query(self, query: str) -> list[float]:
        formatted = f"{_QWEN3_INSTRUCT}{query}" if "qwen" in self.model_name.lower() else query
        return self._encode_batch([formatted])[0]


def build_embedder(config: MemoryConfig) -> Any:
    """Select MLX or fastembed ONNX embedder according to config."""
    use_mlx = config.embed_backend == "mlx" or (
        config.embed_backend == "auto" and config.embed_model.startswith("mlx-community/")
    )
    if use_mlx:
        return MLXEmbedder(config.embed_model, target_dim=config.embed_dim)
    return LocalEmbedder(
        config.embed_model,
        config.models_cache_dir,
        target_dim=config.embed_dim,
        providers=config.ort_providers,
    )


class ZvecVectorStore:
    """Process-coordinated semantic vector side-index powered by zvec."""

    def __init__(
        self,
        config: MemoryConfig,
        embedder: Optional[Any] = None,
    ) -> None:
        self.config = config
        self.index_dir = Path(config.zvec_dir)
        self.manifest_path = self.index_dir.parent / "zvec_manifest.json"
        self.lock_path = self.index_dir.parent / "zvec.lock"
        self.embedder = embedder or build_embedder(config)

    def available(self) -> bool:
        """Return True if vectors are enabled and zvec + embedder packages import."""
        if not self.config.enable_vectors:
            return False
        try:
            import zvec  # noqa: F401
        except ImportError:
            return False
        if isinstance(self.embedder, (LocalEmbedder, MLXEmbedder)):
            return self.embedder.is_supported()
        return True

    def needs_rebuild(self) -> bool:
        if not self.index_dir.exists():
            return True
        manifest = self._read_manifest()
        if not manifest:
            return True
        if manifest.get("schema_version") != _ZVEC_SCHEMA_VERSION:
            return True
        if manifest.get("model") != self.config.embed_model:
            return True
        if self.config.embed_dim > 0 and manifest.get("dim") != self.config.embed_dim:
            return True
        return False

    def _init_zvec_logging(self) -> Any:
        global _ZVEC_INITIALIZED
        import zvec

        if not _ZVEC_INITIALIZED:
            log_dir = self.config.memory_dir / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            sys.stdout.flush()
            saved_fd = os.dup(1)
            try:
                devnull_fd = os.open(os.devnull, os.O_WRONLY)
                try:
                    os.dup2(devnull_fd, 1)
                finally:
                    os.close(devnull_fd)
                zvec.init(
                    log_type=zvec.LogType.FILE,
                    log_dir=str(log_dir),
                    log_basename="zvec.log",
                    log_level=zvec.LogLevel.WARN,
                )
            finally:
                os.dup2(saved_fd, 1)
                os.close(saved_fd)
            _ZVEC_INITIALIZED = True
        return zvec

    @contextmanager
    def _file_lock(self, *, shared: bool = False) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def _write_lock(self) -> Iterator[None]:
        with self._file_lock(shared=False):
            yield

    @contextmanager
    def _read_lock(self) -> Iterator[None]:
        with self._file_lock(shared=True):
            yield

    def _ensure_collection(self, zvec: Any, dim: int, read_only: bool = False) -> Any:
        self.index_dir.parent.mkdir(parents=True, exist_ok=True)
        manifest = self._read_manifest()
        if manifest and (
            manifest.get("dim") != dim
            or manifest.get("model") != self.config.embed_model
            or manifest.get("schema_version") != _ZVEC_SCHEMA_VERSION
        ):
            if read_only:
                return None
            if self.index_dir.exists():
                shutil.rmtree(self.index_dir, ignore_errors=True)

        if self.index_dir.exists() and any(self.index_dir.iterdir()):
            try:
                opt = zvec.CollectionOption(read_only=read_only, enable_mmap=True)
                return zvec.open(str(self.index_dir), opt)
            except Exception:
                if read_only:
                    return None
                # A transient open failure must never discard the user's index.
                raise

        if read_only:
            return None

        schema = zvec.CollectionSchema(
            name="one_memory",
            fields=[
                zvec.FieldSchema(
                    "doc_kind",
                    zvec.DataType.STRING,
                    index_param=zvec.InvertIndexParam(),
                ),
                zvec.FieldSchema(
                    "scope",
                    zvec.DataType.STRING,
                    index_param=zvec.InvertIndexParam(),
                ),
                zvec.FieldSchema(
                    "ws_tree",
                    zvec.DataType.STRING,
                    index_param=zvec.InvertIndexParam(enable_extended_wildcard=True),
                ),
                zvec.FieldSchema(
                    "repo_key",
                    zvec.DataType.STRING,
                    index_param=zvec.InvertIndexParam(),
                ),
                zvec.FieldSchema(
                    "workspace_path",
                    zvec.DataType.STRING,
                ),
                zvec.FieldSchema(
                    "category",
                    zvec.DataType.STRING,
                    index_param=zvec.InvertIndexParam(),
                ),
                zvec.FieldSchema(
                    "source_id",
                    zvec.DataType.STRING,
                    index_param=zvec.InvertIndexParam(),
                ),
            ],
            vectors=zvec.VectorSchema(
                "embedding",
                zvec.DataType.VECTOR_FP32,
                dim,
                index_param=zvec.HnswIndexParam(
                    metric_type=zvec.MetricType.COSINE,
                    m=16,
                    ef_construction=100,
                ),
            ),
        )
        col = zvec.create_and_open(str(self.index_dir), schema)
        self._write_manifest(
            {
                "model": self.config.embed_model,
                "dim": dim,
                "schema_version": _ZVEC_SCHEMA_VERSION,
            }
        )
        return col

    def _read_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.is_file():
            return {}
        try:
            loaded = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_manifest(self, payload: dict[str, Any]) -> None:
        # Replace the file whole: a torn manifest would read as a model change and
        # make the next sync re-embed every record.
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.manifest_path.with_name(self.manifest_path.name + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.manifest_path)

    def _segment_files(self) -> int:
        """Count the files in zvec's numbered segment directories."""
        count = 0
        try:
            with os.scandir(self.index_dir) as entries:
                for entry in entries:
                    if entry.name.isdigit() and entry.is_dir(follow_symlinks=False):
                        with os.scandir(entry.path) as files:
                            count += sum(1 for f in files if f.is_file(follow_symlinks=False))
        except OSError:
            return 0
        return count

    def _compaction_due(self) -> bool:
        # A merge can leave files behind until the next one, so count from the
        # number the last merge left rather than from zero.
        files = self._segment_files()
        merged = int(self._read_manifest().get("compacted_segment_files", 0) or 0)
        return files - (merged if merged <= files else 0) > _COMPACT_AFTER_SEGMENT_FILES

    def _record_compaction(self) -> None:
        """Call under the write lock once the merged collection is closed."""
        manifest = self._read_manifest()
        if manifest:
            manifest["compacted_segment_files"] = self._segment_files()
            self._write_manifest(manifest)

    def upsert_items(self, items: list[dict[str, Any]], *, require_existing: bool = False) -> int:
        """Embed and upsert memory/session/turn items into zvec under a write lock."""
        if not items or not self.available():
            return 0
        zvec = self._init_zvec_logging()
        texts = [str(item["text"]) for item in items]
        vectors = self.embedder.embed_documents(texts)
        if len(vectors) != len(items):
            raise RuntimeError("Embedder returned an incomplete batch")
        dim = len(vectors[0])
        docs = [
            zvec.Doc(
                id=str(item["id"]),
                vectors={"embedding": vec},
                fields={
                    "doc_kind": str(item.get("doc_kind", "memory")),
                    "scope": str(item.get("scope", "workspace")),
                    "ws_tree": _path_tree_key(item.get("workspace_path", "")),
                    "repo_key": _path_key(item.get("repo_root", "")),
                    "workspace_path": normalize_workspace_path(item.get("workspace_path", "")),
                    "category": str(item.get("category", "")),
                    "source_id": str(item.get("source_id", "")),
                },
            )
            for item, vec in zip(items, vectors)
        ]

        with self._write_lock():
            # Repair must never trigger the normal model-change rebuild path.
            if require_existing and (
                self.needs_rebuild() or self._read_manifest().get("dim") != dim
                or not any(self.index_dir.iterdir())
            ):
                raise RuntimeError("Index or embedding dimensions changed during repair")
            col = self._ensure_collection(zvec, dim, read_only=False)
            merged = False
            failed = "Vector write failed. The batch remains pending."

            def write(pending: list[Any]) -> None:
                nonlocal merged
                for start in range(0, len(pending), 64):
                    batch = pending[start : start + 64]
                    statuses = col.upsert(batch)
                    if len(statuses) == len(batch) and all(status.ok() for status in statuses):
                        continue
                    # An optimize() killed early leaves the index readable but refusing
                    # every insert until another optimize() completes.
                    if merged:
                        raise RuntimeError(failed)
                    try:
                        col.optimize()
                    except Exception as exc:
                        raise RuntimeError(failed) from exc
                    merged = True
                    statuses = col.upsert(batch)
                    if len(statuses) != len(batch) or any(not status.ok() for status in statuses):
                        raise RuntimeError(failed)
                col.flush()

            def missing(pending: list[Any]) -> list[Any]:
                found: set[str] = set()
                ids = list(dict.fromkeys(str(doc.id) for doc in pending))
                for start in range(0, len(ids), 256):
                    found.update(col.fetch(ids[start : start + 256], include_vector=False, output_fields=["doc_kind"]))
                return [doc for doc in pending if str(doc.id) not in found]

            try:
                write(docs)
                if not merged and self._compaction_due():
                    try:
                        col.optimize()
                        merged = True
                    except Exception:
                        pass  # The write is flushed; the next writer merges.
                # Right after such a repair, zvec can acknowledge an insert and drop it.
                # Callers mark records synced on return, so confirm every one landed.
                lost = missing(docs)
                if lost:
                    write(lost)
                    if missing(lost):
                        raise RuntimeError(failed)
            finally:
                col.close()
            if merged:
                self._record_compaction()
        return len(docs)

    def delete_ids(self, doc_ids: list[str]) -> None:
        """Delete vector records by ID when a memory is superseded or forgotten."""
        if not doc_ids or not self.available() or not self.index_dir.exists():
            return
        zvec = self._init_zvec_logging()
        manifest = self._read_manifest()
        dim = int(manifest.get("dim", 0) or 0)
        if dim <= 0:
            return
        with self._write_lock():
            col = self._ensure_collection(zvec, dim, read_only=False)
            if col is None:
                return
            try:
                col.delete([str(doc_id) for doc_id in doc_ids])
                col.flush()
            finally:
                col.close()

    def search(
        self,
        query: str,
        *,
        workspace_path: str = "",
        repo_root: str = "",
        scope: str = "all",
        doc_kind: str = "",
        category: str = "",
        topk: int = 12,
        score_ids: Optional[list[str]] = None,
        memory_topk: int = 0,
    ) -> list[dict[str, Any]]:
        """Query zvec using cosine similarity and exact + subfolder + repo metadata filters.

        memory_topk, without doc_kind, also ranks memories on their own under the same
        filters, because conversation turns can fill every top result. Memories found
        only that way follow the ranked hits, marked memory_pass. Both queries share
        one embedding and one opening of the index, which costs far more than a query.

        score_ids names documents, such as keyword hits, whose similarity is wanted even
        outside the top results. They are returned last, marked scored_only, without
        applying the filters.
        """
        if not query.strip() or not self.available() or not self.index_dir.exists():
            return []
        manifest = self._read_manifest()
        dim = int(manifest.get("dim", 0) or 0)
        if dim <= 0:
            return []

        zvec = self._init_zvec_logging()
        qvec = self.embedder.embed_query(query)
        if len(qvec) != dim:
            return []

        ws_tree = _path_tree_key(workspace_path)
        repo_key = _path_key(repo_root)
        clauses: list[str] = []
        if doc_kind:
            clauses.append(f"doc_kind = {_sql_quote(doc_kind)}")
        if category:
            clauses.append(f"category = {_sql_quote(category)}")
        if scope == "global":
            clauses.append("scope = 'global'")
        elif scope == "workspace" and ws_tree:
            ws_parts = [
                f"ws_tree = {_sql_quote(ws_tree)}",
                f"ws_tree LIKE {_sql_quote(ws_tree + '/%')}",
            ]
            if repo_key:
                ws_parts.append(f"repo_key = {_sql_quote(repo_key)}")
            clauses.append(f"({' OR '.join(ws_parts)})")
        elif ws_tree:
            ws_parts = [
                f"ws_tree = {_sql_quote(ws_tree)}",
                f"ws_tree LIKE {_sql_quote(ws_tree + '/%')}",
                "scope = 'global'",
            ]
            if repo_key:
                ws_parts.append(f"repo_key = {_sql_quote(repo_key)}")
            clauses.append(f"({' OR '.join(ws_parts)})")

        filter_expr = " AND ".join(clauses) if clauses else None
        # Each search opens and closes the collection. An open read-only handle holds
        # the collection lock, and while any is open every writer fails, the Stop
        # hook's worker included. Writers merge segments instead, to keep opening cheap.
        with self._read_lock():
            col = self._ensure_collection(zvec, dim, read_only=True)
            if col is None:
                return []
            try:
                def query(k: int, expr: Optional[str]) -> list[Any]:
                    return col.query(_exact_query(zvec, qvec), topk=k, filter=expr)

                hits = query(topk, filter_expr)
                ranked_ids = {str(hit.id) for hit in hits}
                memory_hits: list[Any] = []
                if memory_topk > 0 and not doc_kind:
                    memory_filter = " AND ".join(["doc_kind = 'memory'", *clauses])
                    memory_hits = [hit for hit in query(memory_topk, memory_filter) if str(hit.id) not in ranked_ids]
                    ranked_ids.update(str(hit.id) for hit in memory_hits)
                wanted = [key for key in dict.fromkeys(score_ids or []) if key not in ranked_ids]
                extra = col.fetch(wanted, include_vector=True) if wanted else {}
            finally:
                col.close()

        def entry(key: Any, similarity: float, source: Any, **marks: bool) -> dict[str, Any]:
            fields = dict(getattr(source, "fields", {}) or {})
            return {
                "id": str(key),
                "similarity": round(max(0.0, similarity), 4),
                "doc_kind": fields.get("doc_kind", ""),
                "scope": fields.get("scope", ""),
                "workspace_path": fields.get("workspace_path", ""),
                "category": fields.get("category", ""),
                "source_id": fields.get("source_id", ""),
                **marks,
            }

        def ranked_similarity(hit: Any) -> float:
            return 1.0 - float(getattr(hit, "score", 1.0) or 0.0)

        results = [entry(hit.id, ranked_similarity(hit), hit) for hit in hits]
        results += [entry(hit.id, ranked_similarity(hit), hit, memory_pass=True) for hit in memory_hits]
        for key, doc in extra.items():
            vec = doc.vector("embedding")
            if vec and len(vec) == dim:
                results.append(entry(key, _cosine(qvec, vec), doc, scored_only=True))
        return results

    def count_missing(self, groups: dict[str, list[str]]) -> dict[str, int]:
        return {kind: len(ids) for kind, ids in self.missing_ids(groups).items()}

    def missing_ids(self, groups: dict[str, list[str]]) -> dict[str, list[str]]:
        """Verify document IDs in bounded batches without loading embedding values."""
        if not self.available() or self.needs_rebuild():
            raise RuntimeError("A compatible vector index is required for verification")
        zvec = self._init_zvec_logging()
        with self._read_lock():
            dim = int(self._read_manifest().get("dim", 0))
            col = self._ensure_collection(zvec, dim, read_only=True)
            if col is None:
                raise RuntimeError("Cannot open the vector index for verification")
            try:
                missing = {}
                for kind, ids in groups.items():
                    missing[kind] = []
                    for start in range(0, len(ids), 256):
                        batch = ids[start:start + 256]
                        docs = col.fetch(batch, include_vector=False, output_fields=["doc_kind"])
                        missing[kind].extend(key for key in batch if key not in docs)
                return missing
            finally:
                col.close()

    def status(self) -> dict[str, Any]:
        manifest = self._read_manifest()
        return {
            "enabled": self.config.enable_vectors,
            "available": self.available(),
            "backend": type(self.embedder).__name__,
            "model": self.config.embed_model,
            "configured_dim": self.config.embed_dim,
            "ort_providers": list(self.config.ort_providers),
            "index_dir": str(self.index_dir),
            "indexed_model": manifest.get("model", ""),
            "indexed_dim": manifest.get("dim", 0),
            "segment_files": self._segment_files(),
        }
