"""v1 两阶段精排（Cross-Encoder Reranker）与相关性拒答门控的离线单元测试。"""
from __future__ import annotations

import unittest
from typing import List, Optional, Sequence, Tuple

from src.agent.rag.config import RAGConfig
from src.agent.rag.embeddings import NullEmbeddingProvider
from src.agent.rag.reranker import RerankerProvider
from src.agent.rag.service import RAGService
from src.agent.rag.store import InMemoryRAGStore


class _KeywordCrossEncoder(RerankerProvider):
    """确定性假 Cross-Encoder：精准匹配目标短语给高分，无关内容给极低分。"""

    mode = "mock"
    model_name = "mock-cross-encoder"

    def __init__(self, target_phrase: str, high: float = 0.92, low: float = 0.01):
        self.target_phrase = target_phrase
        self.high = high
        self.low = low

    @property
    def is_available(self) -> bool:
        return True

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: Optional[int] = None,
    ) -> Optional[List[Tuple[int, float]]]:
        scored = [
            (i, self.high if self.target_phrase in doc else self.low)
            for i, doc in enumerate(documents)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_n] if top_n is not None else scored


class _FailingReranker(RerankerProvider):
    """模拟精排服务超时/挂掉，验证 Fail-Open 降级回 RRF。"""

    mode = "mock"
    model_name = "broken-reranker"

    @property
    def is_available(self) -> bool:
        return True

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: Optional[int] = None,
    ) -> Optional[List[Tuple[int, float]]]:
        return None


class TestRAGv1RerankerAndGate(unittest.TestCase):
    def _build_service(self, reranker: RerankerProvider, min_rerank_score: float = 0.0) -> RAGService:
        cfg = RAGConfig(
            embedding_provider="none",
            rerank_provider="none",
            rerank_candidate_k=10,
            min_rerank_score=min_rerank_score,
        )
        svc = RAGService(
            config=cfg,
            store=InMemoryRAGStore(),
            embedder=NullEmbeddingProvider(),
            reranker=reranker,
        )
        svc.ingest_bytes(
            "2025 历史故障案例：刹车片曾出现偶发热衰退波动。".encode("utf-8"),
            "archive_case.md",
            category="general",
            persist_file=False,
        )
        svc.ingest_bytes(
            "2026 正式规范：BP-9045-PRO 高温 300℃ 摩擦系数不低于 0.28。".encode("utf-8"),
            "official_spec.md",
            category="spec",
            persist_file=False,
        )
        return svc

    def test_reranker_promotes_authoritative_hit_to_rank1(self):
        svc = self._build_service(_KeywordCrossEncoder("0.28"), min_rerank_score=0.2)
        hits, meta = svc.search("刹车片高温摩擦系数底线", top_k=2)
        self.assertTrue(meta["reranked"])
        self.assertEqual(meta["mode"], "bm25+rerank")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].chunk.filename, "official_spec.md")
        self.assertAlmostEqual(hits[0].rerank_score, 0.92)
        self.assertEqual(meta["rejected_by_threshold"], 1)

    def test_relevance_gate_rejects_out_of_domain_query_cleanly(self):
        # 故意包含“规范”触发 Stage-1 BM25 误召回，验证 Stage-2 精排拒答门控能彻底拦截
        svc = self._build_service(_KeywordCrossEncoder("不存在的词", low=0.002), min_rerank_score=0.15)
        hits, meta = svc.search("公司食堂午餐规范和年假怎么算？", top_k=5)
        self.assertTrue(meta["reranked"])
        self.assertEqual(hits, [])
        self.assertGreaterEqual(meta["rejected_by_threshold"], 1)

    def test_reranker_outage_fails_open_to_stage1_rrf(self):
        svc = self._build_service(_FailingReranker(), min_rerank_score=0.5)
        hits, meta = svc.search("刹车片高温摩擦系数", top_k=2)
        self.assertFalse(meta["reranked"])
        self.assertTrue(meta["rerank_fallback"])
        self.assertEqual(meta["mode"], "bm25")
        self.assertGreaterEqual(len(hits), 1)


if __name__ == "__main__":
    unittest.main()
