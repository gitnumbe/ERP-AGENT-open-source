"""离线单元测试：分层语义审查路由器、规则误杀修复与工厂集成。"""
from __future__ import annotations

import asyncio
import math
import unittest
from typing import List
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from src.agent.harness import load_harness_config
from src.agent.jev_router import build_review_router
from src.agent.rag.embeddings import EmbeddingProvider
from src.agent.review_policy import ReviewPolicy, ReviewRoute
from src.agent.semantic_router import (
    OpenAICompatCascadeLLM,
    SemanticReviewRouter,
    format_router_state_text,
)


class FakeAxisEmbedder(EmbeddingProvider):
    """可控 2 维单位向量编码器：维度 0 表示 skip 语义，维度 1 表示 review 语义。"""

    def __init__(self, available: bool = True) -> None:
        self._available = available
        self.doc_calls = 0
        self.query_calls = 0

    @property
    def is_available(self) -> bool:
        return self._available

    @property
    def model_name(self) -> str:
        return "fake-axis-2d"

    def _encode_one(self, text: str) -> List[float]:
        if "SKIP_STRONG" in text:
            v = [1.0, 0.0]
        elif "REVIEW_STRONG" in text:
            v = [0.0, 1.0]
        elif "GREY_CASE" in text:
            v = [0.7071, 0.7071]
        else:
            v = [0.6, 0.8]
        norm = math.sqrt(v[0] ** 2 + v[1] ** 2) or 1.0
        return [v[0] / norm, v[1] / norm]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        self.doc_calls += 1
        return [self._encode_one(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        self.query_calls += 1
        return self._encode_one(text)


class FakeCascadeLLM:
    def __init__(self, decision: str = "skip", fail: bool = False) -> None:
        self.decision = decision
        self.fail = fail
        self.calls = 0
        self.is_available = True

    def invoke_state(self, state_payload):
        self.calls += 1
        if self.fail:
            raise RuntimeError("cascade unavailable")
        return ReviewRoute(decision=self.decision, task_type="analysis", reason="fake cascade", checks=["sources"])

    async def ainvoke_state(self, state_payload):
        return self.invoke_state(state_payload)


def _sample_policy(review_margin=0.05, skip_margin=0.05):
    return {
        "version": "test-v0",
        "top_k_anchors": 2,
        "review_margin": review_margin,
        "skip_margin": skip_margin,
        "skip_anchors": [
            {"text": "SKIP_STRONG 寒暄打招呼", "intent": "greeting"},
            {"text": "SKIP_STRONG 术语解释", "intent": "concept"},
        ],
        "review_anchors": [
            {"text": "REVIEW_STRONG 查询库存与订单", "task_type": "inventory", "checks": ["sources"]},
            {"text": "REVIEW_STRONG 多约束对比分析", "task_type": "analysis", "checks": ["comparison", "constraints"]},
        ],
    }


def _payload(text: str, *, prior=None, todos=None, plan: str = ""):
    msgs = list(prior or []) + [{"role": "human", "content": text}]
    return {"recent_messages": msgs, "plan": plan, "todos": str(todos or [])}


class SemanticRouterTests(unittest.TestCase):
    def setUp(self):
        self.config = load_harness_config()

    def test_three_zone_routing_sync_and_async(self):
        embedder = FakeAxisEmbedder()
        cascade = FakeCascadeLLM(decision="skip")
        router = SemanticReviewRouter(embedder=embedder, policy=_sample_policy(), cascade_llm=cascade)

        # 1. 高置信 review：不触发 cascade
        t_rev = router.route_with_trace(_payload("REVIEW_STRONG 帮我核算"))
        self.assertEqual(t_rev.zone, "high_review")
        self.assertEqual(t_rev.route.decision, "review")
        self.assertFalse(t_rev.cascaded_to_llm)
        self.assertEqual(cascade.calls, 0)

        # 2. 高置信 skip：不触发 cascade
        t_skip = router.route_with_trace(_payload("SKIP_STRONG 你好"))
        self.assertEqual(t_skip.zone, "high_skip")
        self.assertEqual(t_skip.route.decision, "skip")
        self.assertFalse(t_skip.cascaded_to_llm)
        self.assertEqual(cascade.calls, 0)

        # 3. 灰色地带：触发 cascade
        t_grey = router.route_with_trace(_payload("GREY_CASE 模糊句子"))
        self.assertEqual(t_grey.zone, "grey_cascade")
        self.assertEqual(t_grey.route.decision, "skip")
        self.assertTrue(t_grey.cascaded_to_llm)
        self.assertEqual(cascade.calls, 1)

        # 4. 异步接口一致
        t_async = asyncio.run(router.aroute_with_trace(_payload("GREY_CASE 模糊句子")))
        self.assertEqual(t_async.zone, "grey_cascade")
        self.assertEqual(cascade.calls, 2)

    def test_grey_without_cascade_and_cascade_failure_fail_closed(self):
        embedder = FakeAxisEmbedder()
        # 无 cascade 时灰色地带保守审查
        router_pure = SemanticReviewRouter(embedder=embedder, policy=_sample_policy(), cascade_llm=None)
        trace = router_pure.route_with_trace(_payload("GREY_CASE 模糊句子"))
        self.assertEqual(trace.zone, "grey_conservative")
        self.assertEqual(trace.route.decision, "review")

        # cascade 抛异常时同样 Fail-Closed
        failing_cascade = FakeCascadeLLM(fail=True)
        router_fail = SemanticReviewRouter(embedder=embedder, policy=_sample_policy(), cascade_llm=failing_cascade)
        t_sync = router_fail.route_with_trace(_payload("GREY_CASE 模糊句子"))
        t_async = asyncio.run(router_fail.aroute_with_trace(_payload("GREY_CASE 模糊句子")))
        self.assertEqual(t_sync.zone, "grey_conservative")
        self.assertEqual(t_sync.route.decision, "review")
        self.assertEqual(t_async.zone, "grey_conservative")
        self.assertEqual(t_async.route.decision, "review")

    def test_unavailable_embedder_fails_closed(self):
        router = SemanticReviewRouter(embedder=FakeAxisEmbedder(available=False), policy=_sample_policy())
        trace = router.route_with_trace(_payload("SKIP_STRONG 你好"))
        self.assertEqual(trace.zone, "fallback")
        self.assertEqual(trace.route.decision, "review")

    def test_hot_reload_policy_reencodes_and_changes_decision(self):
        embedder = FakeAxisEmbedder()
        router = SemanticReviewRouter(embedder=embedder, policy=_sample_policy(review_margin=0.05, skip_margin=0.05))
        # 先触发一次编码
        t1 = router.route_with_trace(_payload("REVIEW_STRONG 业务"))
        self.assertEqual(t1.zone, "high_review")
        self.assertEqual(embedder.doc_calls, 1)

        # 热更新为超高 review_margin -> 同一样本退回灰色地带
        strict_policy = _sample_policy(review_margin=1.5, skip_margin=1.5)
        router.reload_policy(strict_policy)
        t2 = router.route_with_trace(_payload("REVIEW_STRONG 业务"))
        self.assertEqual(embedder.doc_calls, 2)
        self.assertEqual(t2.zone, "grey_conservative")

    def test_format_router_state_text_tags_pending_and_followup(self):
        # 1. 待办状态（包括自定义非 completed 状态）与短追问承接
        txt = format_router_state_text(
            _payload(
                "那第二家呢",
                prior=[
                    {"role": "human", "content": "帮我比较两家刹车片供应商"},
                    {"role": "ai", "content": "第一家单价120元，第二家单价135元"},
                ],
                todos=[{"content": "核对报价", "status": "todo"}],
                plan="1. 比价 2. 下单",
            )
        )
        self.assertIn("[有未完成待办]", txt)
        self.assertIn("[存在执行计划]", txt)
        self.assertIn("[承接上文业务对话:", txt)
        self.assertIn("第一家单价120元", txt)

        # 2. 已完成待办不应误标 pending
        txt_done = format_router_state_text(
            _payload(
                "请帮我详细解释一下供应链管理里安全库存和再订货点这两个术语的概念差异，无需查库",
                todos=[{"content": "老任务", "status": "completed"}],
            )
        )
        self.assertNotIn("[有未完成待办]", txt_done)
        self.assertNotIn("[承接上文业务对话:", txt_done)

    def test_format_router_state_text_no_pollution_on_standalone_pleasantry(self):
        prior = [
            {"role": "human", "content": "帮我比较两家刹车片供应商"},
            {"role": "ai", "content": "第一家单价120元，第二家单价135元"},
        ]
        # 1. 无未完成待办时的独立寒暄/感谢：不得被前文业务对话污染
        for phrase in ("早上好", "下午好", "多谢你的帮助", "辛苦啦", "祝你今天愉快"):
            with self.subTest(phrase=phrase):
                txt = format_router_state_text(_payload(phrase, prior=prior))
                self.assertNotIn("[承接上文业务对话:", txt)
                self.assertEqual(txt, phrase)

        # 2. 寒暄后夹带业务动作：必须保留上文
        mixed = format_router_state_text(_payload("早上好，顺便查下库存", prior=prior))
        self.assertIn("[承接上文业务对话:", mixed)

        # 3. 有未完成待办时的问候：必须保留待办与上文
        pending = format_router_state_text(
            _payload("你好", prior=prior, todos=[{"content": "创建采购订单", "status": "pending"}])
        )
        self.assertIn("[有未完成待办]", pending)
        self.assertIn("[承接上文业务对话:", pending)

    def test_review_policy_rule_false_positive_fixes(self):
        p = ReviewPolicy(self.config)
        # 修复前：被 "下单"/"审查" 子串规则误杀为 review
        self.assertEqual(p.rule({"messages": [HumanMessage(content="什么是下单？")]}).decision, "skip")
        self.assertEqual(p.rule({"messages": [HumanMessage(content="什么是审查？")]}).decision, "skip")
        # 元解释声明不执行：交由语义/模型路由器，不被关键词硬拦
        self.assertIsNone(p.rule({"messages": [HumanMessage(content="解释一下下单和入库的区别，不用执行")]}))
        # 真正混合业务查询/复核：必须依然命中 review
        self.assertEqual(p.rule({"messages": [HumanMessage(content="什么是库存，请查询缺货零件")]}).decision, "review")
        self.assertEqual(p.rule({"messages": [HumanMessage(content="请复核这份结果")]}).decision, "review")
        # 有未完成待办时的寒暄：不能直接 skip
        pending_state = {
            "messages": [HumanMessage(content="你好")],
            "todos": [{"content": "create order", "status": "pending"}],
        }
        self.assertIsNone(p.rule(pending_state))

    def test_review_policy_integration_with_semantic_router(self):
        embedder = FakeAxisEmbedder()
        router = SemanticReviewRouter(embedder=embedder, policy=_sample_policy())
        p = ReviewPolicy(self.config, router)
        out = p.start({"messages": [HumanMessage(content="SKIP_STRONG 只解释一下下单和入库的区别，不用执行")]})
        self.assertEqual(out["review_decision"]["source"], "model")
        self.assertEqual(out["review_decision"]["decision"], "skip")
        self.assertEqual(out.get("rubric", ""), "")
        self.assertEqual(out["_active_rubric"], "")

    def test_factory_supports_semantic_and_tiered(self):
        with patch.dict("os.environ", {"REVIEW_ROUTER_PROVIDER": "semantic"}):
            r1 = build_review_router(self.config["review"])
            self.assertIsInstance(r1, SemanticReviewRouter)
            self.assertIsNone(r1.cascade_llm)

        with patch.dict(
            "os.environ",
            {
                "REVIEW_ROUTER_PROVIDER": "tiered",
                "ROUTER_CASCADE_API_BASE": "https://example.invalid/v1",
                "ROUTER_CASCADE_API_KEY": "dummy-key",
                "ROUTER_CASCADE_MODEL": "Qwen/Qwen2.5-7B-Instruct",
            },
        ):
            r2 = build_review_router(self.config["review"])
            self.assertIsInstance(r2, SemanticReviewRouter)
            self.assertIsInstance(r2.cascade_llm, OpenAICompatCascadeLLM)

    def test_cascade_llm_parser_sanitizes_fields(self):
        llm = OpenAICompatCascadeLLM("https://example.invalid/v1", "dummy")
        raw = '```json\n{"decision": "review", "task_type": "weird_type", "reason": "", "checks": ["sources", "bad_check"]}\n```'
        route = llm._parse(raw)
        self.assertEqual(route.decision, "review")
        self.assertEqual(route.task_type, "default")
        self.assertEqual(route.checks, ["sources"])
        self.assertTrue(route.reason)


if __name__ == "__main__":
    unittest.main()
