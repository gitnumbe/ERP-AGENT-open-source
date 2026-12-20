"""v2 Contextual Retrieval（上下文增强切片与权威度感知）+ v3 Multi-Hop 查询拆解离线单元测试。"""
from __future__ import annotations

import unittest
from typing import List, Optional, Sequence, Tuple

from src.agent.rag.config import RAGConfig
from src.agent.rag.contextualizer import (
    STATUS_ACTIVE_NORMATIVE,
    STATUS_ARCHIVED_OBSOLETE,
    STATUS_HISTORICAL_CASE,
    authority_multiplier,
    extract_document_context,
    query_requests_historical_or_archived,
)
from src.agent.rag.embeddings import NullEmbeddingProvider
from src.agent.rag.models import ChunkRecord, ParsedSection
from src.agent.rag.query_planner import HeuristicQueryDecomposer
from src.agent.rag.reranker import RerankerProvider
from src.agent.rag.service import RAGService
from src.agent.rag.store import InMemoryRAGStore


class _ScoreMapReranker(RerankerProvider):
    """根据文档中命中的标记打固定分，验证权威度校准与多跳覆盖融合。"""

    mode = "mock"
    model_name = "mock-score-map"

    def __init__(self, rules: list[tuple[str, float]]):
        self.rules = rules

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
        scored = []
        for idx, doc in enumerate(documents):
            score = 0.01
            for needle, val in self.rules:
                if needle in doc:
                    score = max(score, val)
            scored.append((idx, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_n] if top_n is not None else scored


class TestRAGv2ContextualAndv3MultiHop(unittest.TestCase):
    def test_document_context_classification_and_history_query_exemption(self):
        active_ctx = extract_document_context(
            filename="procurement_policy_v2026_active.md",
            category="policy",
            description="2026现行制度",
            sections=[ParsedSection(content="> 生效日期：2026年1月1日全面施行", section_path="采购管理制度（2026 现行版）")],
        )
        self.assertEqual(active_ctx.doc_status, STATUS_ACTIVE_NORMATIVE)

        old_ctx = extract_document_context(
            filename="procurement_policy_v2024_archived.md",
            category="policy",
            description="2024旧版",
            sections=[ParsedSection(content="> 文档状态提示：已于2025年底正式废止", section_path="采购管理制度（2024 已废止）")],
        )
        self.assertEqual(old_ctx.doc_status, STATUS_ARCHIVED_OBSOLETE)

        case_ctx = extract_document_context(
            filename="archive_scar_and_audit_cases_2025.md",
            category="general",
            description="历史案例集",
            sections=[ParsedSection(content="> 文档性质：历史复盘案例集，不构成2026现行正式标准", section_path="2025复盘案例集")],
        )
        self.assertEqual(case_ctx.doc_status, STATUS_HISTORICAL_CASE)

        old_chunk = ChunkRecord(
            chunk_id="c1", doc_id="d1", chunk_index=0, content="old", filename="old.md",
            metadata={"doc_status": STATUS_ARCHIVED_OBSOLETE},
        )
        # 默认问现行规定时，旧版文档降权；显式查 2024 旧版时不降权
        self.assertLess(authority_multiplier("单笔采购超过多少钱要进采购委员会？", old_chunk), 1.0)
        self.assertTrue(query_requests_historical_or_archived("2024 年已废止的旧版制度里门槛是多少？"))
        self.assertEqual(authority_multiplier("2024 年已废止的旧版制度里门槛是多少？", old_chunk), 1.0)

    def test_contextual_prefix_and_authority_boost_promote_official_spec_over_case_archive(self):
        cfg = RAGConfig(
            embedding_provider="none",
            rerank_provider="none",
            min_rerank_score=0.08,
            contextual_retrieval_enabled=True,
            contextual_authority_boost=True,
        )
        # 故意给历史案例略高于正式规格书的原始精排分（模拟 PG-02 真实翻车场景）
        reranker = _ScoreMapReranker([("案例四", 0.54), ("1.5 mA", 0.47)])
        svc = RAGService(
            config=cfg,
            store=InMemoryRAGStore(),
            embedder=NullEmbeddingProvider(),
            reranker=reranker,
        )
        svc.ingest_bytes(
            "# 2025 异常复盘案例集（历史档案）\n> 文档性质：不构成 2026 现行正式标准。\n\n## 案例四\n电喷休眠亏电暗电流飙升。".encode("utf-8"),
            "archive_cases.md",
            category="general",
            persist_file=False,
        )
        svc.ingest_bytes(
            "# 电喷电控技术规格书（2026 版）\n> 物料大类：电子电气核心件。\n\n## ECU-250-EFI\n静态暗电流必须 <= 1.5 mA。".encode("utf-8"),
            "ecu_spec.md",
            category="spec",
            persist_file=False,
        )

        # 验证所有切片都被写入了上下文前缀
        chunks = svc.store.query_chunks()
        self.assertTrue(all(c.context_prefix.startswith("[文档上下文]") for c in chunks))

        hits, _ = svc.search("电控待机耗电暗电流底线怎么定的？", top_k=2)
        self.assertEqual(hits[0].chunk.filename, "ecu_spec.md")

    def test_heuristic_query_decomposer_splits_multihop_and_preserves_singlehop(self):
        dec = HeuristicQueryDecomposer()

        # 单跳简单查询和库外无关查询不应被拆解
        self.assertEqual(len(dec.decompose("BP-9045-PRO 刹车片高温摩擦系数是多少？")), 1)
        self.assertEqual(len(dec.decompose("公司总部员工食堂的午餐餐补标准和加班打车报销额度是多少？")), 1)

        # 典型 3 跳复合采购问句应拆成 3 条带主语锚点的独立子查询
        mh1 = "向一家 B 级供应商首次采购 25 万元的 BP-9045-PRO 刹车片，按 2026 规定要走哪级审批、刹车片高温 300℃ 摩擦系数底线是多少、逾期交货每天怎么扣违约金？"
        subs1 = dec.decompose(mh1, max_sub_queries=3)
        self.assertEqual(len(subs1), 3, f"Unexpected sub_queries: {subs1}")
        self.assertTrue(any("审批" in s and "25 万元" in s for s in subs1))
        self.assertTrue(any("BP-9045-PRO" in s and "摩擦系数" in s for s in subs1))
        self.assertTrue(any("B 级供应商" in s and "违约金" in s for s in subs1))

        mh2 = "一家 A 级战略供应商供应的 CH-520-HD 链条，最低破断载荷是多少？该供应商能享受多少比例的免检绿灯以及月结多少天账期？"
        subs2 = dec.decompose(mh2, max_sub_queries=3)
        self.assertEqual(len(subs2), 3, f"Unexpected sub_queries: {subs2}")
        self.assertTrue(any("CH-520-HD" in s and "破断载荷" in s for s in subs2))
        self.assertTrue(any("免检" in s for s in subs2))
        self.assertTrue(any("账期" in s for s in subs2))


if __name__ == "__main__":
    unittest.main()
