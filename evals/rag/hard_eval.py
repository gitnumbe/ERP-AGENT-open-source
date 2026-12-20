"""企业级难例 RAG 消融评测套件（支持五维指标、dev/test 严格隔离与基线保存）。

用法：
  # 跑 test 集纯 BM25 原版基线
  python -m evals.rag.hard_eval --mode bm25 --split test --out evals/rag/results/baseline_v0_bm25_test.json

  # 跑全量 44 题
  python -m evals.rag.hard_eval --mode bm25 --split all --out evals/rag/results/baseline_v0_bm25_all.json
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.rag.config import RAGConfig
from src.agent.rag.embeddings import EmbeddingProvider, NullEmbeddingProvider, build_embedding_provider
from src.agent.rag.models import SearchHit
from src.agent.rag.reranker import NullRerankerProvider, RerankerProvider, build_reranker_provider
from src.agent.rag.service import RAGService
from src.agent.rag.store import InMemoryRAGStore

HARD_CORPUS_DIR = Path(__file__).resolve().parent / "hard_corpus"
HARD_DATASET_PATH = Path(__file__).resolve().parent / "hard_dataset.json"
EVAL_EMBED_CACHE_PATH = PROJECT_ROOT / "data" / "rag_cache" / "eval_embeddings_cache.json"
EVAL_RERANK_CACHE_PATH = PROJECT_ROOT / "data" / "rag_cache" / "eval_rerank_cache.json"

STANDARD_RETRIEVAL_CATEGORIES = ("single_hop_spec", "paraphrase_gap", "disambiguation")


class CachedEmbeddingProvider(EmbeddingProvider):
    """评测专用本地向量缓存包装器（不改动原 Embedding 数值，仅避免消融实验重复发 HTTP 请求）。"""

    def __init__(self, inner: EmbeddingProvider, cache_path: Path = EVAL_EMBED_CACHE_PATH):
        self._inner = inner
        self.mode = inner.mode
        self.model_name = inner.model_name
        self._cache_path = cache_path
        self._cache: dict[str, list[float]] = {}
        self._dirty = False
        if cache_path.is_file():
            try:
                self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

    @property
    def is_available(self) -> bool:
        return self._inner.is_available

    def _key(self, kind: str, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"{self.model_name}::{kind}::{digest}"

    def save(self) -> None:
        if not self._dirty:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        self._dirty = False

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts or not self.is_available:
            return [[] for _ in texts]
        results: list[Optional[list[float]]] = [None] * len(texts)
        missing_idx: list[int] = []
        missing_texts: list[str] = []
        for idx, text in enumerate(texts):
            key = self._key("doc", text)
            cached = self._cache.get(key)
            if cached is not None:
                results[idx] = cached
            else:
                missing_idx.append(idx)
                missing_texts.append(text)
        if missing_texts:
            computed = self._inner.embed_documents(missing_texts)
            for idx, text, vec in zip(missing_idx, missing_texts, computed):
                if vec:
                    self._cache[self._key("doc", text)] = vec
                    self._dirty = True
                results[idx] = vec
            self.save()
        return [r if r is not None else [] for r in results]

    def warm_queries(self, queries: Sequence[str]) -> None:
        """批量预热查询向量（对 openai_compat 而言 query 与 doc 接口一致，大幅减少串行往返）。"""
        if not queries or not self.is_available or self.mode != "openai_compat":
            return
        missing = [q for q in dict.fromkeys(queries) if self._key("query", q) not in self._cache]
        if not missing:
            return
        computed = self._inner.embed_documents(missing)
        for q, vec in zip(missing, computed):
            if vec:
                self._cache[self._key("query", q)] = vec
                self._dirty = True
        self.save()

    def embed_query(self, text: str) -> List[float]:
        if not text or not self.is_available:
            return []
        key = self._key("query", text)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        vec = self._inner.embed_query(text)
        if vec:
            self._cache[key] = vec
            self._dirty = True
            self.save()
        return vec


class CachedRerankerProvider(RerankerProvider):
    """评测专用精排分数缓存包装器（按 model + query + docs 哈希缓存精确分数，方便 dev 阈值校准）。"""

    def __init__(self, inner: RerankerProvider, cache_path: Path = EVAL_RERANK_CACHE_PATH):
        self._inner = inner
        self.mode = inner.mode
        self.model_name = inner.model_name
        self._cache_path = cache_path
        self._cache: dict[str, list[list[float]]] = {}
        if cache_path.is_file():
            try:
                self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

    @property
    def is_available(self) -> bool:
        return self._inner.is_available

    def _key(self, query: str, documents: Sequence[str]) -> str:
        h = hashlib.sha256()
        h.update(self.model_name.encode("utf-8"))
        h.update(b"\x00")
        h.update(query.encode("utf-8"))
        for doc in documents:
            h.update(b"\x01")
            h.update(doc.encode("utf-8"))
        return h.hexdigest()

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: Optional[int] = None,
    ) -> Optional[List[Tuple[int, float]]]:
        if not query or not documents or not self.is_available:
            return []
        key = self._key(query, documents)
        cached = self._cache.get(key)
        if cached is not None:
            paired = [(int(i), float(s)) for i, s in cached]
            return paired[:top_n] if top_n is not None else paired
        res = self._inner.rerank(query, documents, top_n=len(documents))
        if res is None:
            return None
        self._cache[key] = [[int(i), float(s)] for i, s in res]
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        return res[:top_n] if top_n is not None else res


def load_hard_dataset(path: Path = HARD_DATASET_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def validate_dataset_integrity(
    dataset: dict[str, Any],
    corpus_dir: Path = HARD_CORPUS_DIR,
) -> list[str]:
    """校验 ground truth 中的文件名与关键词在源文档中真实存在，避免脏标签。"""
    errors: list[str] = []
    corpus_texts: dict[str, str] = {}

    for doc in dataset.get("corpus", []):
        fname = doc["filename"]
        fpath = corpus_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing corpus file: {fname}")
        else:
            corpus_texts[fname] = fpath.read_text(encoding="utf-8")

    seen_ids: set[str] = set()
    for item in dataset.get("queries", []):
        qid = item.get("id", "<missing>")
        if qid in seen_ids:
            errors.append(f"Duplicate query id: {qid}")
        seen_ids.add(qid)

        if item.get("split") not in {"dev", "test"}:
            errors.append(f"{qid}: invalid split {item.get('split')!r}")

        cat = item.get("category")
        ev_list = item.get("required_evidence", [])
        if cat == "unanswerable":
            if ev_list:
                errors.append(f"{qid}: unanswerable query must have empty required_evidence")
            continue

        if not ev_list:
            errors.append(f"{qid}: positive query has empty required_evidence")
            continue

        for ev in ev_list:
            fname = ev["filename"]
            if fname not in corpus_texts:
                errors.append(f"{qid}: unknown filename {fname}")
                continue
            text = corpus_texts[fname]
            for kw in ev.get("keywords", []):
                if kw not in text:
                    errors.append(f"{qid}: keyword {kw!r} not found in {fname}")

        for dist in item.get("distractor_filenames", []):
            if dist not in corpus_texts:
                errors.append(f"{qid}: unknown distractor filename {dist}")

    return errors


def _hit_matches_evidence(hit: SearchHit, ev: dict[str, Any]) -> bool:
    if hit.chunk.filename != ev["filename"]:
        return False
    searchable = hit.chunk.searchable_text()
    return all(kw in searchable for kw in ev.get("keywords", []))


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 2)


def build_hard_rag_service(
    *,
    mode: str = "bm25",
    rerank_mode: str = "none",
    rerank_candidate_k: int = 20,
    min_rerank_score: float = 0.0,
    contextual: bool = False,
    authority_boost: bool = False,
    decompose_mode: str = "none",
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    corpus_dir: Path = HARD_CORPUS_DIR,
    dataset: Optional[dict[str, Any]] = None,
    use_cache: bool = True,
) -> tuple[RAGService, dict[str, Any]]:
    data = dataset or load_hard_dataset()
    provider = "none" if mode == "bm25" else mode
    base_cfg = RAGConfig.from_env()
    cfg = replace(
        base_cfg,
        embedding_provider=provider,
        rerank_provider=rerank_mode,
        rerank_candidate_k=rerank_candidate_k,
        min_rerank_score=min_rerank_score,
        contextual_retrieval_enabled=contextual,
        contextual_authority_boost=authority_boost,
        query_decompose_mode=decompose_mode,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if mode == "bm25":
        embedder: EmbeddingProvider = NullEmbeddingProvider()
    else:
        raw_embedder = build_embedding_provider(cfg)
        embedder = CachedEmbeddingProvider(raw_embedder) if use_cache else raw_embedder

    if rerank_mode == "none":
        reranker: RerankerProvider = NullRerankerProvider()
    else:
        raw_reranker = build_reranker_provider(cfg)
        reranker = CachedRerankerProvider(raw_reranker) if use_cache else raw_reranker

    svc = RAGService(config=cfg, store=InMemoryRAGStore(), embedder=embedder, reranker=reranker)

    for doc in data["corpus"]:
        svc.ingest_file(
            corpus_dir / doc["filename"],
            category=doc.get("category", "general"),
            description=doc.get("description", ""),
            persist_file=False,
        )
    return svc, svc.stats()


def evaluate_hard_rag(
    *,
    mode: str = "bm25",
    rerank_mode: str = "none",
    rerank_candidate_k: int = 20,
    min_rerank_score: float = 0.0,
    contextual: bool = False,
    authority_boost: bool = False,
    decompose_mode: str = "none",
    split: str = "test",
    top_k: int = 5,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    search_fn: Optional[Callable[[RAGService, str, int], Tuple[List[SearchHit], dict[str, Any]]]] = None,
    label: str = "baseline_v0",
) -> dict[str, Any]:
    dataset = load_hard_dataset()
    integrity_errors = validate_dataset_integrity(dataset)
    if integrity_errors:
        raise ValueError("Hard RAG dataset integrity errors:\n" + "\n".join(integrity_errors))

    svc, stats = build_hard_rag_service(
        mode=mode,
        rerank_mode=rerank_mode,
        rerank_candidate_k=rerank_candidate_k,
        min_rerank_score=min_rerank_score,
        contextual=contextual,
        authority_boost=authority_boost,
        decompose_mode=decompose_mode,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        dataset=dataset,
    )

    queries = [
        q for q in dataset["queries"]
        if split == "all" or q["split"] == split
    ]

    if isinstance(svc.embedder, CachedEmbeddingProvider):
        warm_list: list[str] = [q["query"] for q in queries]
        if svc.query_decomposer.is_enabled:
            for q in queries:
                warm_list.extend(
                    svc.query_decomposer.decompose(
                        q["query"],
                        max_sub_queries=svc.config.query_decompose_max_sub,
                    )
                )
        svc.embedder.warm_queries(warm_list)

    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    # Counters
    std_total = 0
    std_r1 = 0
    std_r3 = 0
    std_r5 = 0
    std_mrr = 0.0

    by_cat: dict[str, dict[str, Any]] = {}
    actual_mode = mode

    for item in queries:
        qid = item["id"]
        cat = item["category"]
        query = item["query"]
        ev_list = item.get("required_evidence", [])
        distractors = set(item.get("distractor_filenames", []))

        if search_fn is not None:
            hits, meta = search_fn(svc, query, top_k)
        else:
            hits, meta = svc.search(query, top_k=top_k)

        if meta.get("mode") and meta.get("mode") != "empty":
            actual_mode = str(meta["mode"])

        lat = float(meta.get("latency_ms", 0.0))
        latencies.append(lat)

        bucket = by_cat.setdefault(
            cat,
            {
                "count": 0,
                "r1": 0,
                "r3": 0,
                "r5": 0,
                "mrr_sum": 0.0,
                "distractor_top1": 0,
                "full_coverage": 0,
                "ev_recall_sum": 0.0,
                "false_positives": 0,
            },
        )
        bucket["count"] += 1

        top_files = [
            {
                "rank": h.rank,
                "filename": h.chunk.filename,
                "section": h.chunk.section_path,
                "score": round(h.score, 6),
                "bm25": round(h.bm25_score, 4) if h.bm25_score is not None else None,
                "vec": round(h.vector_score, 4) if h.vector_score is not None else None,
                "rerank": round(h.rerank_score, 6) if h.rerank_score is not None else None,
            }
            for h in hits[:3]
        ]

        if cat == "unanswerable":
            fp = len(hits) > 0
            if fp:
                bucket["false_positives"] += 1
            details.append(
                {
                    "id": qid,
                    "split": item["split"],
                    "category": cat,
                    "query": query,
                    "passed": not fp,
                    "hit_count": len(hits),
                    "top_raw_rerank_score": meta.get("top_raw_rerank_score"),
                    "top_hits": top_files,
                    "latency_ms": lat,
                }
            )
            continue

        if cat == "multi_hop":
            ev_ranks: list[Optional[int]] = []
            for ev in ev_list:
                matched_rank = None
                for h in hits:
                    if _hit_matches_evidence(h, ev):
                        matched_rank = h.rank
                        break
                ev_ranks.append(matched_rank)
            hit_ev = sum(1 for r in ev_ranks if r is not None)
            ev_recall = hit_ev / len(ev_list)
            full_cov = hit_ev == len(ev_list)
            bucket["ev_recall_sum"] += ev_recall
            if full_cov:
                bucket["full_coverage"] += 1
            details.append(
                {
                    "id": qid,
                    "split": item["split"],
                    "category": cat,
                    "query": query,
                    "passed": full_cov,
                    "evidence_ranks": ev_ranks,
                    "evidence_recall": round(ev_recall, 4),
                    "decomposed": meta.get("decomposed", False),
                    "sub_queries": meta.get("sub_queries"),
                    "top_hits": top_files,
                    "latency_ms": lat,
                }
            )
            continue

        # Standard single-evidence categories: single_hop_spec / paraphrase_gap / disambiguation
        std_total += 1
        ev = ev_list[0]
        found_rank: Optional[int] = None
        for h in hits:
            if _hit_matches_evidence(h, ev):
                found_rank = h.rank
                break

        distractor_top1 = bool(hits and hits[0].chunk.filename in distractors)
        if distractor_top1:
            bucket["distractor_top1"] += 1

        if found_rank is not None:
            if found_rank <= 1:
                std_r1 += 1
                bucket["r1"] += 1
            if found_rank <= 3:
                std_r3 += 1
                bucket["r3"] += 1
            if found_rank <= 5:
                std_r5 += 1
                bucket["r5"] += 1
            std_mrr += 1.0 / found_rank
            bucket["mrr_sum"] += 1.0 / found_rank

        details.append(
            {
                "id": qid,
                "split": item["split"],
                "category": cat,
                "query": query,
                "passed": found_rank is not None and found_rank <= 3,
                "rank": found_rank,
                "distractor_top1": distractor_top1,
                "expected": ev,
                "top_hits": top_files,
                "latency_ms": lat,
            }
        )

    category_summary: dict[str, dict[str, Any]] = {}
    for cat, b in by_cat.items():
        n = b["count"]
        if cat == "unanswerable":
            category_summary[cat] = {
                "queries": n,
                "false_positive_rate": round(b["false_positives"] / n, 4),
                "clean_reject_rate": round((n - b["false_positives"]) / n, 4),
            }
        elif cat == "multi_hop":
            category_summary[cat] = {
                "queries": n,
                "full_coverage@5": round(b["full_coverage"] / n, 4),
                "avg_evidence_recall@5": round(b["ev_recall_sum"] / n, 4),
            }
        else:
            entry = {
                "queries": n,
                "recall@1": round(b["r1"] / n, 4),
                "recall@3": round(b["r3"] / n, 4),
                "recall@5": round(b["r5"] / n, 4),
                "mrr": round(b["mrr_sum"] / n, 4),
            }
            if cat == "disambiguation":
                entry["distractor_top1_rate"] = round(b["distractor_top1"] / n, 4)
            category_summary[cat] = entry

    return {
        "label": label,
        "split": split,
        "requested_mode": mode,
        "actual_mode": actual_mode,
        "embedding_model": svc.embedder.model_name,
        "rerank_mode": rerank_mode,
        "rerank_model": svc.reranker.model_name,
        "rerank_candidate_k": rerank_candidate_k,
        "min_rerank_score": min_rerank_score,
        "contextual": contextual,
        "authority_boost": authority_boost,
        "decompose_mode": decompose_mode,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "top_k": top_k,
        "corpus_docs": stats["document_count"],
        "corpus_chunks": stats["chunk_count"],
        "total_queries": len(queries),
        "standard_retrieval_overall": {
            "queries": std_total,
            "recall@1": round(std_r1 / std_total, 4) if std_total else 0.0,
            "recall@3": round(std_r3 / std_total, 4) if std_total else 0.0,
            "recall@5": round(std_r5 / std_total, 4) if std_total else 0.0,
            "mrr": round(std_mrr / std_total, 4) if std_total else 0.0,
        },
        "by_category": category_summary,
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "p95_latency_ms": _p95(latencies),
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ERP-AGENT 五维难例 RAG 消融评测")
    parser.add_argument("--mode", choices=["bm25", "local", "openai_compat"], default="bm25")
    parser.add_argument("--rerank", choices=["none", "openai_compat", "local"], default="none")
    parser.add_argument("--rerank-k", type=int, default=20)
    parser.add_argument("--min-rerank-score", type=float, default=0.0)
    parser.add_argument("--contextual", action="store_true", help="启用 v2 Contextual Retrieval 上下文增强切片")
    parser.add_argument("--authority-boost", action="store_true", help="启用 v2 文档生命周期权威度校准")
    parser.add_argument("--decompose", choices=["none", "heuristic", "llm"], default="none", help="启用 v3 Multi-Hop 查询拆解")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=600)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    parser.add_argument("--label", default="baseline_v0")
    parser.add_argument("--out", default="", help="将评测 JSON 写入指定路径")
    args = parser.parse_args()

    report = evaluate_hard_rag(
        mode=args.mode,
        rerank_mode=args.rerank,
        rerank_candidate_k=args.rerank_k,
        min_rerank_score=args.min_rerank_score,
        contextual=args.contextual,
        authority_boost=args.authority_boost,
        decompose_mode=args.decompose,
        split=args.split,
        top_k=args.top_k,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        label=args.label,
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_only = {k: v for k, v in report.items() if k != "details"}
    print(json.dumps(summary_only, ensure_ascii=False, indent=2))

    failures = [d for d in report["details"] if not d["passed"]]
    print(f"\nFailed / imperfect cases ({len(failures)}/{report['total_queries']}):")
    for f in failures[:12]:
        print(f"  - [{f['id']}|{f['category']}] {f['query']}")
        if f["category"] == "multi_hop":
            print(f"      evidence_ranks={f['evidence_ranks']} top3={[t['filename'] for t in f['top_hits']]}")
        elif f["category"] == "unanswerable":
            print(f"      hit_count={f['hit_count']} top3={[ (t['filename'], t['bm25']) for t in f['top_hits'] ]}")
        else:
            print(f"      rank={f['rank']} distractor_top1={f['distractor_top1']} top3={[t['filename'] for t in f['top_hits']]}")


if __name__ == "__main__":
    main()
