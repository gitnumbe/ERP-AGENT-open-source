"""双路混合检索器：向量语义检索 + BM25 关键词检索 + RRF 倒数排名融合。"""
from __future__ import annotations

import time
from typing import Any, List, Optional, Tuple

from ..memory.scoring import bm25, tokenize
from .config import RAGConfig
from .contextualizer import authority_multiplier
from .embeddings import EmbeddingProvider
from .index import HybridSearchIndex
from .models import ChunkRecord, SearchHit
from .query_planner import NullQueryDecomposer, QueryDecomposer
from .reranker import NullRerankerProvider, RerankerProvider
from .store import BaseRAGStore


def _cosine_scores(query_vec: list[float], chunks: list[ChunkRecord]) -> list[Optional[float]]:
    """计算 query 与候选切片的余弦相似度（向量已 L2 归一化，点积即余弦相似度）。"""
    if not query_vec:
        return [None] * len(chunks)

    dim = len(query_vec)
    valid_indices: list[int] = []
    valid_vecs: list[list[float]] = []
    for idx, chunk in enumerate(chunks):
        emb = chunk.embedding
        if emb and len(emb) == dim:
            valid_indices.append(idx)
            valid_vecs.append(emb)

    if not valid_indices:
        return [None] * len(chunks)

    scores: list[Optional[float]] = [None] * len(chunks)
    try:
        import numpy as np

        mat = np.asarray(valid_vecs, dtype=np.float32)
        q = np.asarray(query_vec, dtype=np.float32)
        dots = mat @ q
        for pos, val in zip(valid_indices, dots.tolist()):
            scores[pos] = float(val)
    except Exception:
        for pos, vec in zip(valid_indices, valid_vecs):
            scores[pos] = sum(a * b for a, b in zip(query_vec, vec))
    return scores


class HybridRetriever:
    """结合语义向量与中英混合 BM25 的 RRF 混合检索器。"""

    def __init__(
        self,
        store: BaseRAGStore,
        embedder: EmbeddingProvider,
        config: RAGConfig,
        reranker: Optional[RerankerProvider] = None,
        decomposer: Optional[QueryDecomposer] = None,
        index: Optional[HybridSearchIndex] = None,
    ):
        self.store = store
        self.embedder = embedder
        self.config = config
        self.reranker = reranker or NullRerankerProvider()
        self.decomposer = decomposer or NullQueryDecomposer()
        self.index = index or HybridSearchIndex()

    def _stage1_brute_force(
        self,
        cleaned_query: str,
        candidates: list[ChunkRecord],
        doc_tokens: list[list[str]],
    ) -> Tuple[List[Tuple[ChunkRecord, float, Optional[float], float]], bool]:
        query_tokens = tokenize(cleaned_query)
        bm25_raw = bm25(query_tokens, doc_tokens) if query_tokens else [0.0] * len(candidates)

        query_vec: list[float] = []
        if self.embedder.is_available and self.config.vector_weight > 0:
            query_vec = self.embedder.embed_query(cleaned_query)

        vec_raw = _cosine_scores(query_vec, candidates)
        has_vector = any(v is not None for v in vec_raw)

        rrf_k = self.config.rrf_k
        vec_ranks: dict[int, int] = {}
        if has_vector:
            vec_order = [
                idx
                for idx, val in sorted(
                    enumerate(vec_raw),
                    key=lambda pair: pair[1] if pair[1] is not None else -1.0,
                    reverse=True,
                )
                if val is not None and val >= self.config.min_vector_similarity
            ]
            for rank_pos, idx in enumerate(vec_order, start=1):
                vec_ranks[idx] = rank_pos

        bm25_ranks: dict[int, int] = {}
        bm25_order = [
            idx
            for idx, val in sorted(
                enumerate(bm25_raw),
                key=lambda pair: pair[1],
                reverse=True,
            )
            if val >= self.config.min_bm25_score
        ]
        for rank_pos, idx in enumerate(bm25_order, start=1):
            bm25_ranks[idx] = rank_pos

        fused_entries: list[tuple[ChunkRecord, float, Optional[float], float]] = []
        v_w = self.config.vector_weight if has_vector else 0.0
        b_w = self.config.bm25_weight if has_vector else 1.0

        active_indices = set(vec_ranks.keys()) | set(bm25_ranks.keys())
        for idx in active_indices:
            score = 0.0
            if idx in vec_ranks and v_w > 0:
                score += v_w / (rrf_k + vec_ranks[idx])
            if idx in bm25_ranks and b_w > 0:
                score += b_w / (rrf_k + bm25_ranks[idx])
            if score > 0:
                fused_entries.append((candidates[idx], score, vec_raw[idx], bm25_raw[idx]))

        fused_entries.sort(
            key=lambda item: (
                item[1],
                item[2] if item[2] is not None else -1.0,
                item[3],
            ),
            reverse=True,
        )
        return fused_entries, has_vector

    def _stage2_rerank_and_finalize(
        self,
        cleaned_query: str,
        fused_entries: List[Tuple[ChunkRecord, float, Optional[float], float]],
        has_vector: bool,
        k: int,
    ) -> Tuple[List[SearchHit], dict[str, Any]]:
        # Stage-2 Cross-Encoder 精排（Dual-View 解耦）+ 文档权威度校准 + 相关性拒答门槛（Fail-Open）
        hits: list[SearchHit] = []
        reranked_used = False
        rerank_fallback = False
        rerank_candidates = 0
        rejected_by_threshold = 0
        top_raw_rerank: Optional[float] = None

        if self.reranker.is_available and fused_entries:
            pool_limit = max(k, self.config.rerank_candidate_k)
            pool = fused_entries[:pool_limit]
            rerank_candidates = len(pool)
            use_dual = self.config.dual_view_rerank
            doc_texts = [
                chunk.rerank_text() if use_dual else chunk.searchable_text()
                for chunk, *_ in pool
            ]
            reranked = self.reranker.rerank(cleaned_query, doc_texts, top_n=len(pool))
            if reranked is not None:
                reranked_used = True
                if reranked:
                    top_raw_rerank = round(reranked[0][1], 6)
                threshold = self.config.min_rerank_score
                use_auth = self.config.contextual_authority_boost
                adjusted: list[tuple[int, float, float]] = []
                for pos, raw_score in reranked:
                    chunk = pool[pos][0]
                    mult = authority_multiplier(cleaned_query, chunk) if use_auth else 1.0
                    adj_score = raw_score * mult
                    adjusted.append((pos, adj_score, raw_score))
                adjusted.sort(key=lambda item: (item[1], item[2]), reverse=True)

                kept = [item for item in adjusted if item[1] >= threshold]
                rejected_by_threshold = len(adjusted) - len(kept)
                for rank_num, (pos, adj_score, _raw_score) in enumerate(kept[:k], start=1):
                    chunk, _rrf_score, v_score, b_score = pool[pos]
                    hit = SearchHit(
                        chunk=chunk,
                        score=adj_score,
                        rank=rank_num,
                        vector_score=v_score,
                        bm25_score=b_score,
                        rerank_score=adj_score,
                    )
                    hit.citation = hit.format_citation()
                    hits.append(hit)
            else:
                rerank_fallback = True

        if not reranked_used:
            entries = fused_entries
            if self.config.contextual_authority_boost and entries:
                entries = sorted(
                    entries,
                    key=lambda item: (
                        item[1] * authority_multiplier(cleaned_query, item[0]),
                        item[2] if item[2] is not None else -1.0,
                        item[3],
                    ),
                    reverse=True,
                )
            for rank_num, (chunk, score, v_score, b_score) in enumerate(entries[:k], start=1):
                hit = SearchHit(
                    chunk=chunk,
                    score=score,
                    rank=rank_num,
                    vector_score=v_score,
                    bm25_score=b_score,
                )
                hit.citation = hit.format_citation()
                hits.append(hit)

        base_mode = "hybrid" if has_vector else "bm25"
        mode = f"{base_mode}+rerank" if reranked_used else base_mode
        meta = {
            "mode": mode,
            "embedding_model": self.embedder.model_name if has_vector else "bm25-only",
            "reranked": reranked_used,
            "rerank_model": self.reranker.model_name if reranked_used else "none",
            "rerank_candidates": rerank_candidates,
            "rerank_fallback": rerank_fallback,
            "dual_view_rerank": self.config.dual_view_rerank if reranked_used else False,
            "rejected_by_threshold": rejected_by_threshold,
            "top_raw_rerank_score": top_raw_rerank,
        }
        return hits, meta

    def _search_single_indexed(
        self,
        cleaned_query: str,
        *,
        k: int,
        category: Optional[str],
        doc_id: Optional[str],
        user_id: Optional[str],
        include_shared: bool,
    ) -> Tuple[List[SearchHit], dict[str, Any], int]:
        query_vec: list[float] = []
        if self.embedder.is_available and self.config.vector_weight > 0:
            query_vec = self.embedder.embed_query(cleaned_query)

        fused_entries, has_vector, total_candidates = self.index.search_stage1(
            cleaned_query,
            query_vec,
            category=category,
            doc_id=doc_id,
            user_id=user_id,
            include_shared=include_shared,
            vector_weight=self.config.vector_weight,
            bm25_weight=self.config.bm25_weight,
            rrf_k=self.config.rrf_k,
            min_vector_similarity=self.config.min_vector_similarity,
            min_bm25_score=self.config.min_bm25_score,
        )
        hits, meta = self._stage2_rerank_and_finalize(cleaned_query, fused_entries, has_vector, k)
        return hits, meta, total_candidates

    def _search_single_brute(
        self,
        cleaned_query: str,
        candidates: list[ChunkRecord],
        doc_tokens: list[list[str]],
        k: int,
    ) -> Tuple[List[SearchHit], dict[str, Any]]:
        fused_entries, has_vector = self._stage1_brute_force(cleaned_query, candidates, doc_tokens)
        return self._stage2_rerank_and_finalize(cleaned_query, fused_entries, has_vector, k)

    @staticmethod
    def _merge_multihop_hits(
        sub_results: list[list[SearchHit]],
        top_k: int,
    ) -> list[SearchHit]:
        """覆盖优先轮询融合（Coverage-First Round-Robin）：
        保证每个通过拒答门槛的子问题都能优先占据前排坑位，防止单一话题垄断 Top-K。
        """
        merged: list[SearchHit] = []
        seen_ids: set[str] = set()
        max_depth = max((len(r) for r in sub_results), default=0)

        for depth in range(max_depth):
            round_candidates: list[SearchHit] = []
            for hits in sub_results:
                if depth < len(hits):
                    round_candidates.append(hits[depth])
            # 同轮次内按得分降序，优先放相关性最高的子问题命中
            round_candidates.sort(key=lambda h: h.score, reverse=True)
            for hit in round_candidates:
                if hit.chunk.chunk_id in seen_ids:
                    continue
                seen_ids.add(hit.chunk.chunk_id)
                cloned = SearchHit(
                    chunk=hit.chunk,
                    score=hit.score,
                    rank=len(merged) + 1,
                    vector_score=hit.vector_score,
                    bm25_score=hit.bm25_score,
                    rerank_score=hit.rerank_score,
                )
                cloned.citation = cloned.format_citation()
                merged.append(cloned)
                if len(merged) >= top_k:
                    return merged
        return merged

    def search(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        category: Optional[str] = None,
        doc_id: Optional[str] = None,
        user_id: Optional[str] = None,
        include_shared: bool = True,
    ) -> Tuple[List[SearchHit], dict[str, Any]]:
        t0 = time.perf_counter()
        cleaned_query = (query or "").strip()
        k = max(1, min(int(top_k or self.config.default_top_k), self.config.max_top_k))

        if not cleaned_query:
            return [], {
                "mode": "empty",
                "total_candidates": 0,
                "hit_count": 0,
                "latency_ms": 0.0,
            }

        sub_queries = (
            self.decomposer.decompose(
                cleaned_query,
                max_sub_queries=self.config.query_decompose_max_sub,
            )
            if self.decomposer.is_enabled
            else [cleaned_query]
        )

        if self.config.use_indexed_search:
            self.index.ensure_fresh(self.store)
            if self.index.chunk_count == 0:
                return [], {
                    "mode": "empty",
                    "total_candidates": 0,
                    "hit_count": 0,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                }

            if len(sub_queries) <= 1:
                hits, sub_meta, total_candidates = self._search_single_indexed(
                    cleaned_query,
                    k=k,
                    category=category or None,
                    doc_id=doc_id or None,
                    user_id=user_id,
                    include_shared=include_shared,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                meta = {
                    **sub_meta,
                    "indexed": True,
                    "decomposed": False,
                    "sub_queries": [cleaned_query],
                    "total_candidates": total_candidates,
                    "hit_count": len(hits),
                    "top_score": round(hits[0].score, 6) if hits else 0.0,
                    "latency_ms": latency_ms,
                }
                return hits, meta

            sub_results: list[list[SearchHit]] = []
            sub_metas: list[dict[str, Any]] = []
            total_candidates = 0
            per_sub_k = max(3, k)
            for sq in sub_queries:
                shits, smeta, total_candidates = self._search_single_indexed(
                    sq,
                    k=per_sub_k,
                    category=category or None,
                    doc_id=doc_id or None,
                    user_id=user_id,
                    include_shared=include_shared,
                )
                sub_results.append(shits)
                sub_metas.append(smeta)

            hits = self._merge_multihop_hits(sub_results, top_k=k)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            base_meta = sub_metas[0]
            raw_scores = [m["top_raw_rerank_score"] for m in sub_metas if m.get("top_raw_rerank_score") is not None]
            meta = {
                **base_meta,
                "indexed": True,
                "mode": f"{base_meta['mode']}+multihop",
                "decomposed": True,
                "sub_queries": sub_queries,
                "rejected_by_threshold": sum(int(m.get("rejected_by_threshold", 0)) for m in sub_metas),
                "top_raw_rerank_score": max(raw_scores) if raw_scores else None,
                "total_candidates": total_candidates,
                "hit_count": len(hits),
                "top_score": round(hits[0].score, 6) if hits else 0.0,
                "latency_ms": latency_ms,
            }
            return hits, meta

        # Legacy O(N) 全量扫描路径（保留用于压测对比或降级开关）
        candidates = self.store.query_chunks(
            category=category or None,
            doc_id=doc_id or None,
            user_id=user_id,
            include_shared=include_shared,
        )
        if not candidates:
            return [], {
                "mode": "empty",
                "total_candidates": 0,
                "hit_count": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        doc_tokens = [tokenize(c.searchable_text()) for c in candidates]

        if len(sub_queries) <= 1:
            hits, sub_meta = self._search_single_brute(cleaned_query, candidates, doc_tokens, k)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            meta = {
                **sub_meta,
                "indexed": False,
                "decomposed": False,
                "sub_queries": [cleaned_query],
                "total_candidates": len(candidates),
                "hit_count": len(hits),
                "top_score": round(hits[0].score, 6) if hits else 0.0,
                "latency_ms": latency_ms,
            }
            return hits, meta

        sub_results = []
        sub_metas = []
        per_sub_k = max(3, k)
        for sq in sub_queries:
            shits, smeta = self._search_single_brute(sq, candidates, doc_tokens, per_sub_k)
            sub_results.append(shits)
            sub_metas.append(smeta)

        hits = self._merge_multihop_hits(sub_results, top_k=k)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        base_meta = sub_metas[0]
        raw_scores = [m["top_raw_rerank_score"] for m in sub_metas if m.get("top_raw_rerank_score") is not None]
        meta = {
            **base_meta,
            "indexed": False,
            "mode": f"{base_meta['mode']}+multihop",
            "decomposed": True,
            "sub_queries": sub_queries,
            "rejected_by_threshold": sum(int(m.get("rejected_by_threshold", 0)) for m in sub_metas),
            "top_raw_rerank_score": max(raw_scores) if raw_scores else None,
            "total_candidates": len(candidates),
            "hit_count": len(hits),
            "top_score": round(hits[0].score, 6) if hits else 0.0,
            "latency_ms": latency_ms,
        }
        return hits, meta
