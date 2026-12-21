"""离线单元测试 + 真实 LangGraph / FastAPI E2E：DAG 树状分支会话管理器。"""
from __future__ import annotations

import unittest
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from src.agent.session_dag import (
    CheckpointNotFoundError,
    SessionDAGManager,
    sanitize_state_for_branch,
)
from src.api_view.api.branches import router as branches_router
from src.api_view.api.branches import set_dag_runtime_resolver


class FakeChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def _build_offline_agent(responses: list[AIMessage]) -> tuple[Any, InMemorySaver, InMemoryStore]:
    checkpointer = InMemorySaver()
    store = InMemoryStore()
    model = FakeChatModel(responses=responses)
    agent = create_agent(model=model, tools=[], checkpointer=checkpointer, store=store)
    return agent, checkpointer, store


class SessionDAGTests(unittest.TestCase):
    def test_in_thread_time_travel_fork_creates_true_dag_branch_point_without_mutating_parent(self):
        agent, _, store = _build_offline_agent(
            [
                AIMessage(content="主线第1轮：已查询两家报价"),
                AIMessage(content="主线第2轮：推荐选择供应商A直接下单"),
                AIMessage(content="分支B第2轮：改为继续向供应商B询价压价"),
            ]
        )
        manager = SessionDAGManager(store=store)
        tid = "t-main-dag"
        cfg = {"configurable": {"thread_id": tid}}

        agent.invoke({"messages": [HumanMessage(content="查一下刹车片报价")]}, cfg)
        turn1_ckpt = agent.get_state(cfg).config["configurable"]["checkpoint_id"]

        agent.invoke({"messages": [HumanMessage(content="按方案A下单")]}, cfg)
        turn2_main_ckpt = agent.get_state(cfg).config["configurable"]["checkpoint_id"]

        # 从 turn1_ckpt 时光倒流分叉出平行分支 B
        branch_rec = manager.fork_checkpoint(
            agent,
            tid,
            turn1_ckpt,
            label="plan-B-rfq",
            user_id="alice",
            next_input={"messages": [HumanMessage(content="改成向供应商B询价")]},
        )
        self.assertEqual(branch_rec.mode, "in_thread")
        self.assertEqual(branch_rec.origin_checkpoint_id, turn1_ckpt)
        self.assertNotEqual(branch_rec.head_checkpoint_id, turn2_main_ckpt)

        dag = manager.build_dag(agent, tid, user_id="alice")
        self.assertIn(turn1_ckpt, dag["branch_points"], msg="turn1 must become a true DAG branch point")
        self.assertIn(turn2_main_ckpt, dag["leaves"], msg="main line leaf must remain intact")
        self.assertIn(branch_rec.head_checkpoint_id, dag["leaves"])
        self.assertIn("[BRANCH]", dag["ascii_tree"])
        self.assertIn("plan-B-rfq", dag["ascii_tree"])

        # 双分支对比必须识别公共前缀 + 各自独有分叉消息
        diff = manager.compare_branches(
            agent,
            thread_a=tid,
            thread_b=tid,
            ckpt_a=turn2_main_ckpt,
            ckpt_b=branch_rec.head_checkpoint_id,
        )
        self.assertGreaterEqual(diff["shared_prefix_count"], 2)
        self.assertTrue(any("方案A" in m["content"] for m in diff["branch_a_unique_messages"]))
        self.assertTrue(any("供应商B" in m["content"] for m in diff["branch_b_unique_messages"]))

    def test_isolated_thread_fork_clones_history_and_strips_transient_approval_state(self):
        # 1. 直接验证安全净化器剥离全部瞬态审批/中断/污点键
        dirty_state = {
            "messages": [HumanMessage(content="hi")],
            "plan": "step 1",
            "_review_write_attempted": True,
            "_review_signals": ["tool_error"],
            "review_result": {"verdict": "satisfied"},
            "hitl_edited_tool_calls": {"c1": {"name": "order_create"}},
            "_rubric_evaluations": [{"ok": True}],
            "_current_grading_run_id": "run-123",
            "__interrupt__": [{"value": "approve?"}],
            "_security_tainted": True,
        }
        clean = sanitize_state_for_branch(dirty_state)
        self.assertIn("messages", clean)
        self.assertIn("plan", clean)
        for forbidden in (
            "_review_write_attempted",
            "_review_signals",
            "review_result",
            "hitl_edited_tool_calls",
            "_rubric_evaluations",
            "_current_grading_run_id",
            "__interrupt__",
            "_security_tainted",
        ):
            self.assertNotIn(forbidden, clean)

        # 2. 真实 LangGraph 跨线程物化分叉
        agent, _, store = _build_offline_agent(
            [
                AIMessage(content="主线完成报价对比"),
                AIMessage(content="隔离分支试算：数量翻倍后总价上涨100%"),
            ]
        )
        manager = SessionDAGManager(store=store)
        src_tid = "t-source"
        agent.invoke({"messages": [HumanMessage(content="对比两家报价")]}, {"configurable": {"thread_id": src_tid}})
        ckpt = agent.get_state({"configurable": {"thread_id": src_tid}}).config["configurable"]["checkpoint_id"]

        iso = manager.fork_to_new_thread(
            agent,
            src_tid,
            ckpt,
            label="double-qty-sim",
            user_id="bob",
            next_input={"messages": [HumanMessage(content="试算数量翻倍")]},
        )
        self.assertEqual(iso.mode, "isolated_thread")
        self.assertNotEqual(iso.thread_id, src_tid)

        src_msgs = agent.get_state({"configurable": {"thread_id": src_tid}}).values["messages"]
        iso_msgs = agent.get_state({"configurable": {"thread_id": iso.thread_id}}).values["messages"]
        self.assertEqual(len(src_msgs), 2, msg="source thread MUST NOT be mutated by isolated fork")
        self.assertEqual(len(iso_msgs), 4)

    def test_invalid_checkpoint_id_raises_not_found_error(self):
        agent, _, store = _build_offline_agent([AIMessage(content="hello")])
        manager = SessionDAGManager(store=store)
        agent.invoke({"messages": [HumanMessage(content="hi")]}, {"configurable": {"thread_id": "t-one"}})

        with self.assertRaises(CheckpointNotFoundError):
            manager.fork_checkpoint(agent, "t-one", "non-existent-ckpt")
        with self.assertRaises(CheckpointNotFoundError):
            manager.fork_to_new_thread(agent, "t-one", "non-existent-ckpt")
        with self.assertRaises(CheckpointNotFoundError):
            manager.compare_branches(agent, thread_a="t-one", thread_b="missing-thread")

    def test_store_backed_branch_registry_persists_cross_thread_lineage(self):
        agent, _, store = _build_offline_agent([AIMessage(content="ok"), AIMessage(content="alt")])
        m1 = SessionDAGManager(store=store)
        agent.invoke({"messages": [HumanMessage(content="base")]}, {"configurable": {"thread_id": "t-lin"}})
        ckpt = agent.get_state({"configurable": {"thread_id": "t-lin"}}).config["configurable"]["checkpoint_id"]
        rec = m1.fork_to_new_thread(agent, "t-lin", ckpt, label="lineage-check", user_id="u1")

        # 换一个全新 SessionDAGManager 实例仍能从 Store 读取血缘关系
        m2 = SessionDAGManager(store=store)
        found = m2.registry.get("u1", rec.branch_id)
        self.assertIsNotNone(found)
        self.assertEqual(found.origin_thread_id, "t-lin")
        dag = m2.build_dag(agent, "t-lin", user_id="u1")
        self.assertEqual(len(dag["branches"]), 1)
        self.assertIn("lineage-check", dag["ascii_tree"])

    def test_fastapi_session_dag_endpoints_e2e(self):
        agent, _, store = _build_offline_agent(
            [
                AIMessage(content="基线回答"),
                AIMessage(content="分叉模拟回答"),
            ]
        )
        manager = SessionDAGManager(store=store)
        tid = "t-api-dag"
        agent.invoke({"messages": [HumanMessage(content="查询库存")]}, {"configurable": {"thread_id": tid}})
        ckpt = agent.get_state({"configurable": {"thread_id": tid}}).config["configurable"]["checkpoint_id"]

        async def _resolver(_uid: str):
            return agent, manager

        app = FastAPI()
        app.include_router(branches_router)
        set_dag_runtime_resolver(_resolver)
        try:
            client = TestClient(app)

            # 1. GET /tree
            r_tree = client.get(f"/api/sessions/{tid}/tree?user_id=alice")
            self.assertEqual(r_tree.status_code, 200)
            self.assertIn("ascii_tree", r_tree.json())
            self.assertGreaterEqual(r_tree.json()["node_count"], 1)

            # 2. POST /fork (isolated_thread)
            r_fork = client.post(
                f"/api/sessions/{tid}/fork",
                json={
                    "checkpoint_id": ckpt,
                    "label": "what-if-double",
                    "user_id": "alice",
                    "mode": "isolated_thread",
                    "prompt": "假如数量翻倍呢",
                },
            )
            self.assertEqual(r_fork.status_code, 200)
            branch_tid = r_fork.json()["branch"]["thread_id"]
            self.assertNotEqual(branch_tid, tid)

            # 3. GET /compare
            r_cmp = client.get(
                f"/api/sessions/compare?thread_a={tid}&thread_b={branch_tid}&user_id=alice"
            )
            self.assertEqual(r_cmp.status_code, 200)
            cmp_data = r_cmp.json()
            self.assertEqual(cmp_data["shared_prefix_count"], 2)
            self.assertEqual(len(cmp_data["branch_a_unique_messages"]), 0)
            self.assertEqual(len(cmp_data["branch_b_unique_messages"]), 2)

            # 4. 404 on invalid checkpoint
            r_404 = client.post(
                f"/api/sessions/{tid}/fork",
                json={"checkpoint_id": "missing-id", "user_id": "alice"},
            )
            self.assertEqual(r_404.status_code, 404)
        finally:
            set_dag_runtime_resolver(None)


if __name__ == "__main__":
    unittest.main()
