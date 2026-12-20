"""v4 嵌入式倒排/连续矩阵索引与 Dual-View 双视图解耦的离线单元测试。"""
from __future__ import annotations

import math
import unittest
from typing import List, Optional, Sequence, Tuple

from src.agent.rag.config import RAGConfig
from src.agent.rag.embeddings import EmbeddingProvider, NullEmbeddingProvider
from src.agent.rag.reranker import RerankerProvider
from src.agent.rag.service import RAGService
from src.agent.rag.store import InMemoryRAGStore


class _DeterministicHashEmbedder(EmbeddingProvider):
    """确定性 16 维假向量提供器，验证倒排+连续向量矩阵与暴力扫描的数学等价性。"""

    mode = "mock"
    model_name = "mock-hash-16d"

    @property
    def is_available(self) -> bool:
        return True

    def _vec(self, text: str) -> List[float]:
        vals = [0.0] * 16
        for idx, ch in enumerate(text):
            vals[(ord(ch) + idx) % 16] += 1.0
        norm = math.sqrt(sum(v * v for v in vals)) or 1.0
        return [v / norm for v in vals]

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vec(text)


class _SpyReranker(RerankerProvider):
    """记录 Stage-2 精排实际收到的文档文本，验证 Dual-View 确实剥离了上下文前缀。"""

    mode = "mock"
    model_name = "spy-reranker"

    def __init__(self) -> None:
        self.received_docs: list[str] = []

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
        self.received_docs = list(documents)
        out = [(i, 0.9 - 0.05 * i) for i in range(len(documents))]
        return out[:top_n] if top_n is not None else out


class TestHybridSearchIndexAndDualView(unittest.TestCase):
    def test_indexed_search_matches_brute_force_rankings_and_scores(self):
        docs = [
            ("policy.md", "policy", "单笔采购超过 20 万元须提交采购委员会审批，由总经理签批。"),
            ("spec.md", "spec", "BP-9045-PRO 高温陶瓷刹车片执行 GB 5763-2018，300℃ 摩擦系数不低于 0.28。"),
            ("contract.md", "contract", "A 级战略供应商执行月结 45 天，逾期交付每日扣 0.3% 违约金。"),
            ("sop.md", "sop", "来料检验不合格开具 SCAR 异常单，供方须 24 小时响应、7 个工作日交 8D 报告。"),
        ]

        def build(indexed: bool) -> RAGService:
            cfg = RAGConfig(
                embedding_provider="none",
                rerank_provider="none",
                use_indexed_search=indexed,
            )
            svc = RAGService(
                config=cfg,
                store=InMemoryRAGStore(),
                embedder=_DeterministicHashEmbedder(),
            )
            for fname, cat, text in docs:
                svc.ingest_bytes(text.encode("utf-8"), fname, category=cat, persist_file=False)
            return svc

        svc_idx = build(True)
        svc_brute = build(False)

        for query in ["BP-9045-PRO 刹车片摩擦系数", "20 万元采购委员会审批", "SCAR 8D 报告"]:
            hits_i, meta_i = svc_idx.search(query, top_k=3)
            hits_b, meta_b = svc_brute.search(query, top_k=3)
            self.assertTrue(meta_i["indexed"])
            self.assertFalse(meta_b["indexed"])
            self.assertEqual([h.chunk.filename for h in hits_i], [h.chunk.filename for h in hits_b])
            for hi, hb in zip(hits_i, hits_b):
                self.assertAlmostEqual(hi.score, hb.score, places=5)
                self.assertAlmostEqual(hi.bm25_score or 0.0, hb.bm25_score or 0.0, places=5)

    def test_index_invalidates_automatically_on_ingest_and_delete(self):
        cfg = RAGConfig(embedding_provider="none", rerank_provider="none", use_indexed_search=True)
        svc = RAGService(config=cfg, store=InMemoryRAGStore(), embedder=NullEmbeddingProvider())

        r1 = svc.ingest_bytes("刹车片高温摩擦系数 0.28".encode("utf-8"), "a.md", category="spec", persist_file=False)
        hits1, _ = svc.search("刹车片摩擦系数", top_k=3)
        self.assertEqual([h.chunk.filename for h in hits1], ["a.md"])

        # 新增私密文档，验证索引自动刷新且严格隔离 user scope
        svc.ingest_bytes(
            "刹车片专属报价优惠 15%".encode("utf-8"),
            "private.md",
            category="contract",
            scope="user:u_alice",
            user_id="u_alice",
            persist_file=False,
        )
        hits_bob, _ = svc.search("刹车片报价", user_id="u_bob", top_k=5)
        self.assertEqual([h.chunk.filename for h in hits_bob], ["a.md"])

        hits_alice, _ = svc.search("刹车片报价", user_id="u_alice", top_k=5)
        self.assertIn("private.md", [h.chunk.filename for h in hits_alice])

        # 删除 a.md 后索引立刻失效更新
        self.assertTrue(svc.delete_doc(r1.document.doc_id))
        hits_after_del, _ = svc.search("刹车片摩擦系数", user_id="u_bob", top_k=5)
        self.assertEqual(hits_after_del, [])

    def test_dual_view_keeps_context_in_stage1_but_strips_boilerplate_in_stage2_rerank(self):
        spy = _SpyReranker()
        cfg = RAGConfig(
            embedding_provider="none",
            rerank_provider="none",
            contextual_retrieval_enabled=True,
            dual_view_rerank=True,
            use_indexed_search=True,
        )
        svc = RAGService(
            config=cfg,
            store=InMemoryRAGStore(),
            embedder=NullEmbeddingProvider(),
            reranker=spy,
        )
        svc.ingest_bytes(
            "# 品质异常 SOP\n> 文档编号：SOP-2026-08 适用于多部门审核。\n\n## MRB 特采\n轻微划痕可申请特采扣 5% 折让。".encode("utf-8"),
            "sop.md",
            category="sop",
            persist_file=False,
        )

        chunk = svc.store.query_chunks()[0]
        self.assertIn("[文档上下文]", chunk.searchable_text())
        self.assertNotIn("[文档上下文]", chunk.rerank_text())

        hits, meta = svc.search("轻微划痕特采扣折让", top_k=1)
        self.assertEqual(len(hits), 1)
        self.assertTrue(meta["dual_view_rerank"])
        self.assertEqual(len(spy.received_docs), 1)
        self.assertNotIn("[文档上下文]", spy.received_docs[0])
        self.assertIn("轻微划痕可申请特采", spy.received_docs[0])


if __name__ == "__main__":
    unittest.main()
