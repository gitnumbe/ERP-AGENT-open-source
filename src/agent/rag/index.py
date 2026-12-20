"""嵌入式高性能混合索引引擎（倒排 BM25 索引 + 连续 float32 向量矩阵）。

解决原版 retriever 每次查询的三大 O(N) 性能瓶颈：
1. 每次查询全量重分词所有候选切片；
2. 每次查询现场重建 BM25 TF/DF 词频表；
3. 每次查询把 Python list[list[float]] 重复拷贝为 NumPy 矩阵。

通过按 store.revision 自动增量/按需重建倒排表与连续 BLAS 矩阵，
零额外数据库运维（无需另起 Milvus/ES 容器）即可将千级/五千级切片检索延迟压缩 1~2 个数量级。
"""
from __future__ import annotations

import math
import threading
from typing import Dict, List, Optional, Sequence, Tuple

from ..memory.scoring import tokenize
from .models import ChunkRecord
from .store import BaseRAGStore, _scope_matches


class HybridSearchIndex:
    """进程内倒排 BM25 + 连续浮点向量矩阵索引（线程安全、自动脏失效）。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._lock = threading.RLock()
        self._built_revision: int = -1
        self._chunks: list[ChunkRecord] = []
        # 倒排索引：term -> [(chunk_idx, precomputed_bm25_term_weight), ...]
        self._postings: Dict[str, List[Tuple[int, float]]] = {}
        # 连续向量矩阵（按维度分组，兼容同一库混用不同维度的平滑迁移）
        self._vec_dim: int = 0
        self._vec_matrix = None  # Optional[np.ndarray], shape (M, D), float32
        self._vec_indices: list[int] = []  # matrix row -> chunk index in self._chunks

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def invalidate(self) -> None:
        with self._lock:
            self._built_revision = -1

    def ensure_fresh(self, store: BaseRAGStore) -> None:
        """若底层存储 revision 发生变化，重建倒排表与连续向量矩阵。"""
        rev = store.revision
        if rev > 0 and self._built_revision == rev:
            return
        with self._lock:
            rev = store.revision
            if rev > 0 and self._built_revision == rev:
                return
            all_chunks = store.query_chunks()
            self._rebuild(all_chunks, rev)

    def _rebuild(self, chunks: Sequence[ChunkRecord], revision: int) -> None:
        self._chunks = list(chunks)
        n_docs = len(self._chunks)
        postings: Dict[str, List[Tuple[int, float]]] = {}

        if n_docs > 0:
            tokenized_docs: list[list[str]] = []
            df: Dict[str, int] = {}
            lengths: list[int] = []
            for chunk in self._chunks:
                toks = tokenize(chunk.searchable_text())
                tokenized_docs.append(toks)
                lengths.append(len(toks))
                for term in set(toks):
                    df[term] = df.get(term, 0) + 1

            avgdl = (sum(lengths) / n_docs) or 1.0
            k1 = self.k1
            b = self.b
            idfs = {
                term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
                for term, freq in df.items()
            }

            for idx, (toks, dl) in enumerate(zip(tokenized_docs, lengths)):
                if not toks:
                    continue
                tf: Dict[str, int] = {}
                for term in toks:
                    tf[term] = tf.get(term, 0) + 1
                dl_norm = k1 * (1.0 - b + b * (dl / avgdl))
                for term, freq in tf.items():
                    weight = idfs[term] * (freq * (k1 + 1.0)) / (freq + dl_norm)
                    postings.setdefault(term, []).append((idx, weight))

        self._postings = postings

        # 构建连续 float32 矩阵用于单次 BLAS GEMV
        vec_indices: list[int] = []
        valid_vecs: list[list[float]] = []
        vec_dim = 0
        for idx, chunk in enumerate(self._chunks):
            emb = chunk.embedding
            if emb:
                if vec_dim == 0:
                    vec_dim = len(emb)
                if len(emb) == vec_dim:
                    vec_indices.append(idx)
                    valid_vecs.append(emb)

        self._vec_dim = vec_dim
        self._vec_indices = vec_indices
        if valid_vecs:
            try:
                import numpy as np

                self._vec_matrix = np.ascontiguousarray(valid_vecs, dtype=np.float32)
            except Exception:
                self._vec_matrix = valid_vecs
        else:
            self._vec_matrix = None

        self._built_revision = revision

    def _allowed_mask(
        self,
        *,
        category: Optional[str],
        doc_id: Optional[str],
        user_id: Optional[str],
        include_shared: bool,
    ) -> Optional[set[int]]:
        """无过滤条件时返回 None（走最快无掩码路径）；有过滤条件时返回允许的索引集合。"""
        if not category and not doc_id and user_id is None:
            return None
        allowed: set[int] = set()
        for idx, chunk in enumerate(self._chunks):
            if doc_id and chunk.doc_id != doc_id:
                continue
            if category and chunk.category != category:
                continue
            if not _scope_matches(chunk.scope, user_id, include_shared):
                continue
            allowed.add(idx)
        return allowed

    def search_stage1(
        self,
        query: str,
        query_vec: Sequence[float],
        *,
        category: Optional[str] = None,
        doc_id: Optional[str] = None,
        user_id: Optional[str] = None,
        include_shared: bool = True,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
        rrf_k: int = 60,
        min_vector_similarity: float = 0.25,
        min_bm25_score: float = 0.05,
    ) -> Tuple[List[Tuple[ChunkRecord, float, Optional[float], float]], bool, int]:
        """执行索引加速的 Stage-1 双路召回与 RRF 融合。

        Returns:
            (fused_entries, has_vector, total_candidates)
            fused_entries 每项为 (chunk, rrf_score, vec_score, bm25_score)
        """
        with self._lock:
            n_total = len(self._chunks)
            if n_total == 0:
                return [], False, 0

            allowed = self._allowed_mask(
                category=category,
                doc_id=doc_id,
                user_id=user_id,
                include_shared=include_shared,
            )
            total_candidates = n_total if allowed is None else len(allowed)
            if total_candidates == 0:
                return [], False, 0

            # 1. 倒排表 BM25（仅遍历命中 query term 的 posting 列表）
            bm25_scores: Dict[int, float] = {}
            q_terms = set(tokenize(query))
            for term in q_terms:
                plist = self._postings.get(term)
                if not plist:
                    continue
                if allowed is None:
                    for idx, weight in plist:
                        bm25_scores[idx] = bm25_scores.get(idx, 0.0) + weight
                else:
                    for idx, weight in plist:
                        if idx in allowed:
                            bm25_scores[idx] = bm25_scores.get(idx, 0.0) + weight

            bm25_ranks: Dict[int, int] = {}
            if bm25_scores:
                bm25_order = [
                    idx
                    for idx, val in sorted(bm25_scores.items(), key=lambda p: p[1], reverse=True)
                    if val >= min_bm25_score
                ]
                for rank_pos, idx in enumerate(bm25_order, start=1):
                    bm25_ranks[idx] = rank_pos

            # 2. 连续 BLAS 矩阵向量点积（单次 mat @ q）
            vec_scores: Dict[int, float] = {}
            vec_ranks: Dict[int, int] = {}
            has_vector = False
            if query_vec and self._vec_matrix is not None and len(query_vec) == self._vec_dim:
                try:
                    import numpy as np

                    q_arr = np.asarray(query_vec, dtype=np.float32)
                    dots = (self._vec_matrix @ q_arr).tolist()
                except Exception:
                    dots = [
                        sum(a * b for a, b in zip(query_vec, row))
                        for row in self._vec_matrix
                    ]

                if allowed is None:
                    for pos, sim in enumerate(dots):
                        c_idx = self._vec_indices[pos]
                        vec_scores[c_idx] = float(sim)
                else:
                    for pos, sim in enumerate(dots):
                        c_idx = self._vec_indices[pos]
                        if c_idx in allowed:
                            vec_scores[c_idx] = float(sim)

                has_vector = len(vec_scores) > 0
                if has_vector:
                    vec_order = [
                        idx
                        for idx, val in sorted(vec_scores.items(), key=lambda p: p[1], reverse=True)
                        if val >= min_vector_similarity
                    ]
                    for rank_pos, idx in enumerate(vec_order, start=1):
                        vec_ranks[idx] = rank_pos

            # 3. RRF 倒数排名融合
            v_w = vector_weight if has_vector else 0.0
            b_w = bm25_weight if has_vector else 1.0
            active_indices = set(vec_ranks.keys()) | set(bm25_ranks.keys())
            fused: list[tuple[int, float, Optional[float], float]] = []
            for idx in active_indices:
                score = 0.0
                if idx in vec_ranks and v_w > 0:
                    score += v_w / (rrf_k + vec_ranks[idx])
                if idx in bm25_ranks and b_w > 0:
                    score += b_w / (rrf_k + bm25_ranks[idx])
                if score > 0:
                    fused.append((idx, score, vec_scores.get(idx), bm25_scores.get(idx, 0.0)))

            fused.sort(
                key=lambda item: (
                    item[1],
                    item[2] if item[2] is not None else -1.0,
                    item[3],
                ),
                reverse=True,
            )

            entries = [
                (self._chunks[idx], score, v_sc, b_sc)
                for idx, score, v_sc, b_sc in fused
            ]
            return entries, has_vector, total_candidates
