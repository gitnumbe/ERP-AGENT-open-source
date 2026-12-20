"""v4 检索扩展性压测：对比旧版 O(N) 全量扫描 vs 新版倒排+连续向量矩阵索引（74 / 1,000 / 5,000 切片）。

用法：
  python -m evals.rag.scale_bench --out evals/rag/results/v4_scale_bench.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, List, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.rag.hard_eval import build_hard_rag_service, load_hard_dataset
from src.agent.rag.config import RAGConfig
from src.agent.rag.embeddings import EmbeddingProvider
from src.agent.rag.models import ChunkRecord, DocumentRecord
from src.agent.rag.retriever import HybridRetriever
from src.agent.rag.store import InMemoryRAGStore


class _FixedQueryEmbedder(EmbeddingProvider):
    """压测用固定 1024 维查询向量（剥离网络波动，纯测本地 Stage-1 检索引擎算力开销）。"""

    mode = "bench"
    model_name = "bench-1024d"

    def __init__(self, dim: int = 1024, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(dim).astype(np.float32)
        vec /= float(np.linalg.norm(vec))
        self._q = vec.tolist()

    @property
    def is_available(self) -> bool:
        return True

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._q for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._q


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 2)


def _build_scaled_store(base_chunks: list[ChunkRecord], target_chunks: int, dim: int = 1024) -> InMemoryRAGStore:
    store = InMemoryRAGStore()
    rng = np.random.default_rng(2026)
    mat = rng.standard_normal((target_chunks, dim)).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    mat = mat / norms

    chunks_per_doc = 20
    num_docs = math.ceil(target_chunks / chunks_per_doc)
    cursor = 0
    for d_idx in range(num_docs):
        doc_id = f"bench_doc_{d_idx:04d}"
        doc_chunks: list[ChunkRecord] = []
        for c_idx in range(chunks_per_doc):
            if cursor >= target_chunks:
                break
            template = base_chunks[cursor % len(base_chunks)]
            doc_chunks.append(
                ChunkRecord(
                    chunk_id=f"{doc_id}#c{c_idx}",
                    doc_id=doc_id,
                    chunk_index=c_idx,
                    content=f"[批次-{d_idx:04d}] {template.content}",
                    filename=f"batch_{d_idx:04d}_{template.filename}",
                    section_path=template.section_path,
                    category=template.category,
                    scope="shared",
                    owner_id="bench",
                    char_count=len(template.content),
                    embedding=mat[cursor].tolist(),
                )
            )
            cursor += 1
        doc = DocumentRecord(
            doc_id=doc_id,
            filename=f"batch_{d_idx:04d}.md",
            file_ext=".md",
            file_hash=f"hash_{d_idx:04d}",
            file_size=1024,
            category="spec",
            chunk_count=len(doc_chunks),
            embedding_mode="bench",
        )
        store.save_document_and_chunks(doc, doc_chunks)
    return store


def run_scale_benchmark(scales: Sequence[int] = (74, 1000, 5000)) -> dict[str, Any]:
    dataset = load_hard_dataset()
    base_svc, _ = build_hard_rag_service(mode="bm25", dataset=dataset)
    base_chunks = base_svc.store.query_chunks()
    bench_queries = [q["query"] for q in dataset["queries"][:15]]
    embedder = _FixedQueryEmbedder(dim=1024)

    rows: list[dict[str, Any]] = []
    for n_chunks in scales:
        store = _build_scaled_store(base_chunks, n_chunks, dim=1024)

        cfg_legacy = RAGConfig(
            embedding_provider="none",
            rerank_provider="none",
            use_indexed_search=False,
        )
        ret_legacy = HybridRetriever(store, embedder, cfg_legacy)

        cfg_indexed = RAGConfig(
            embedding_provider="none",
            rerank_provider="none",
            use_indexed_search=True,
        )
        ret_indexed = HybridRetriever(store, embedder, cfg_indexed)

        # 单独测量索引一次性构建耗时
        t_build = time.perf_counter()
        ret_indexed.index.ensure_fresh(store)
        index_build_ms = round((time.perf_counter() - t_build) * 1000, 2)

        # 预热 1 次避免 NumPy/BLAS 首次初始化抖动
        ret_legacy.search(bench_queries[0], top_k=5)
        ret_indexed.search(bench_queries[0], top_k=5)

        legacy_lats: list[float] = []
        indexed_lats: list[float] = []
        for q in bench_queries:
            _, m_leg = ret_legacy.search(q, top_k=5)
            _, m_idx = ret_indexed.search(q, top_k=5)
            legacy_lats.append(float(m_leg["latency_ms"]))
            indexed_lats.append(float(m_idx["latency_ms"]))

        legacy_avg = round(sum(legacy_lats) / len(legacy_lats), 2)
        indexed_avg = round(sum(indexed_lats) / len(indexed_lats), 2)
        speedup = round(legacy_avg / max(0.01, indexed_avg), 2)

        rows.append(
            {
                "chunks": n_chunks,
                "vector_dim": 1024,
                "queries_measured": len(bench_queries),
                "index_build_ms": index_build_ms,
                "legacy_brute_avg_ms": legacy_avg,
                "legacy_brute_p95_ms": _p95(legacy_lats),
                "indexed_avg_ms": indexed_avg,
                "indexed_p95_ms": _p95(indexed_lats),
                "speedup_x": speedup,
            }
        )

    return {"benchmark": "stage1_hybrid_scale_v4", "results": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 规模扩展延迟压测（旧版全量扫描 vs 倒排+连续矩阵索引）")
    parser.add_argument("--out", default="", help="输出 JSON 路径")
    args = parser.parse_args()

    report = run_scale_benchmark()
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
