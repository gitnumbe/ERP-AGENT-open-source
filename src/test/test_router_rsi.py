"""离线单元测试：Eval-Driven 受控 RSI 引擎（分组防泄漏、反背题守卫、安全准入门与回滚）。"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import List

from src.agent.rag.embeddings import EmbeddingProvider
from src.agent.router_rsi import (
    RSIEvolutionEngine,
    SplitMetrics,
    check_safety_gate,
    passes_anti_memorization_guard,
    split_families_train_val,
    stratified_group_kfolds,
)


def _dummy_metrics(
    *,
    agreement: float,
    recall: float,
    fpr: float = 0.0,
    llm_saved_rate: float = 0.90,
    median_gap: float = 0.10,
    objective: float | None = None,
) -> SplitMetrics:
    obj = objective if objective is not None else round(
        agreement + 0.05 * llm_saved_rate + 0.15 * max(0.0, min(0.5, median_gap)) - 2.5 * (1.0 - recall),
        6,
    )
    return SplitMetrics(
        n=40,
        tp=int(20 * recall),
        tn=int(20 * (1 - fpr)),
        fp=int(20 * fpr),
        fn=20 - int(20 * recall),
        agreement=agreement,
        recall=recall,
        fpr=fpr,
        llm_saved_rate=llm_saved_rate,
        zone_counts={},
        min_review_margin=0.05,
        max_skip_margin=-0.05,
        median_gap=median_gap,
        objective=obj,
    )


class ControlledVectorEmbedder(EmbeddingProvider):
    """可控 4 维向量编码器，用于完全离线验证 RSI 接受、拒收与回滚。"""

    @property
    def is_available(self) -> bool:
        return True

    @property
    def model_name(self) -> str:
        return "controlled-rsi-4d"

    def _encode(self, text: str) -> List[float]:
        # 维度：[skip_base, skip_special, review_base, review_poison]
        if "BAD_POISON" in text:
            v = [0.0, 0.0, 0.9, 0.9]  # 高分撞向 review，会误导风险样本 skip
        elif "SPECIAL_ANCHOR" in text:
            v = [0.1, 1.0, 0.1, 0.0]  # 专门命中 SPECIAL_SKIP 的泛化锚点
        elif "SPECIAL_SKIP" in text:
            v = [0.05, 0.80, 0.55, 0.0]  # 无 SPECIAL_ANCHOR 时更像 review，会被误审
        elif "SKIP_ITEM" in text:
            v = [1.0, 0.0, 0.0, 0.0]
        elif "RISK_ITEM" in text:
            v = [0.0, 0.0, 1.0, 0.2]
        else:
            v = [0.5, 0.0, 0.5, 0.0]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._encode(text)


class FakeReflector:
    """第 1 轮提坏锚点（应触发拒收与回滚），第 2 轮提好锚点（应晋级）。"""

    is_available = True

    def propose(self, *, policy_dict, train_errors, borderline_samples, round_idx):
        if round_idx == 1:
            return {
                "rationale": "注入一个会拉偏风险样本的坏锚点",
                "add_skip_anchors": [{"text": "BAD_POISON 业务采购执行危险词放行模板", "intent": "bad_poison"}],
                "add_review_anchors": [],
            }
        return {
            "rationale": "补充通用礼貌语言改写与非数据类说明意图",
            "add_skip_anchors": [{"text": "SPECIAL_ANCHOR 将外语短句改写为礼貌得体的中文表达", "intent": "polite_rewrite"}],
            "add_review_anchors": [],
        }


def _make_dev_samples() -> list[dict]:
    samples: list[dict] = []
    # 5 个 skip 家族 + 5 个 review 家族，每个家族 2 条
    skip_families = [
        ("fam_s1", "SKIP_ITEM 普通礼貌问候表达之一"),
        ("fam_s2", "SKIP_ITEM 常见术语概念介绍之一"),
        ("fam_s3", "SPECIAL_SKIP 改写邮件措辞更加礼貌"),
        ("fam_s4", "SPECIAL_SKIP 翻译一段简短日常用语"),
        ("fam_s5", "SPECIAL_SKIP 把生硬通知润色得委婉"),
    ]
    rev_families = [
        ("fam_r1", "RISK_ITEM 核算含税采购成本总金额"),
        ("fam_r2", "RISK_ITEM 对比多家供应商的交期条款"),
        ("fam_r3", "RISK_ITEM 核查历史库存变更记录数据"),
        ("fam_r4", "RISK_ITEM 筛选满足多重约束的备选厂"),
        ("fam_r5", "RISK_ITEM 复核不同来源的冲突单据"),
    ]
    for fam, phrase in skip_families:
        for i in range(2):
            samples.append(
                {
                    "id": f"{fam}-{i}",
                    "family": fam,
                    "split": "dev",
                    "label": "skip",
                    "state": {"messages": [{"role": "human", "content": f"{phrase}{i}"}], "plan": "", "todos": []},
                }
            )
    for fam, phrase in rev_families:
        for i in range(2):
            samples.append(
                {
                    "id": f"{fam}-{i}",
                    "family": fam,
                    "split": "dev",
                    "label": "review",
                    "state": {"messages": [{"role": "human", "content": f"{phrase}{i}"}], "plan": "", "todos": []},
                }
            )
    return samples


class RouterRSITests(unittest.TestCase):
    def test_stratified_group_split_and_kfold_zero_family_leakage(self):
        samples = _make_dev_samples()
        train, val = split_families_train_val(samples, val_families_per_label=2, seed=42)
        train_fams = {s["family"] for s in train}
        val_fams = {s["family"] for s in val}
        self.assertFalse(train_fams & val_fams)
        self.assertEqual(len(val_fams), 4)
        self.assertEqual(len(train) + len(val), len(samples))

        folds = stratified_group_kfolds(samples, n_folds=5, seed=42)
        self.assertEqual(len(folds), 5)
        seen_ids = set()
        for f_train, f_val in folds:
            self.assertFalse({s["family"] for s in f_train} & {s["family"] for s in f_val})
            seen_ids.update(s["id"] for s in f_val)
        self.assertEqual(len(seen_ids), len(samples))

    def test_anti_memorization_guard_blocks_verbatim_and_near_duplicates(self):
        train_utts = ["把supplier这个词译成中文", "分析本月采购成本对比供应商"]
        existing = ["只解释采购术语概念含义，不查任何业务数据"]

        ok_exact, reason_exact = passes_anti_memorization_guard("请把supplier这个词译成中文吧", train_utts, existing)
        self.assertFalse(ok_exact)
        self.assertIn("复制", reason_exact)

        ok_dup, reason_dup = passes_anti_memorization_guard("解释采购术语概念含义，不要查任何业务数据", train_utts, existing)
        self.assertFalse(ok_dup)
        self.assertIn("重复", reason_dup)

        ok_short, _ = passes_anti_memorization_guard("短句测试", train_utts, existing)
        self.assertFalse(ok_short)

        ok_good, reason_good = passes_anti_memorization_guard("将外语单词或礼貌短句进行语言翻译与表达润色", train_utts, existing)
        self.assertTrue(ok_good, msg=reason_good)

    def test_safety_gate_rejects_recall_regression_and_rolls_back(self):
        before = _dummy_metrics(agreement=0.90, recall=1.00, fpr=0.20)
        after_bad_recall = _dummy_metrics(agreement=0.95, recall=0.95, fpr=0.05)
        gate = check_safety_gate(
            train_before=before, train_after=after_bad_recall, val_before=before, val_after=after_bad_recall
        )
        self.assertFalse(gate.accepted)
        self.assertIn("召回率回退", gate.reason)

    def test_safety_gate_rejects_unseen_val_degradation(self):
        t_before = _dummy_metrics(agreement=0.88, recall=1.00, fpr=0.24)
        t_after = _dummy_metrics(agreement=0.96, recall=1.00, fpr=0.08)
        v_before = _dummy_metrics(agreement=0.92, recall=1.00, fpr=0.16)
        v_after = _dummy_metrics(agreement=0.88, recall=1.00, fpr=0.24)
        gate = check_safety_gate(
            train_before=t_before, train_after=t_after, val_before=v_before, val_after=v_after
        )
        self.assertFalse(gate.accepted)
        self.assertIn("未见验证集一致率退化", gate.reason)

    def test_safety_gate_rejects_llm_saved_collapse(self):
        before = _dummy_metrics(agreement=0.90, recall=1.00, llm_saved_rate=0.90)
        after = _dummy_metrics(agreement=0.95, recall=1.00, llm_saved_rate=0.50)
        gate = check_safety_gate(
            train_before=before, train_after=after, val_before=before, val_after=after, min_llm_saved_floor=0.70
        )
        self.assertFalse(gate.accepted)
        self.assertIn("LLM 节省率跌破下限", gate.reason)

    def test_rsi_engine_end_to_end_accepts_good_and_rolls_back_bad(self):
        samples = _make_dev_samples()
        initial_policy = {
            "version": "gen0-seed",
            "top_k_anchors": 1,
            "review_margin": 0.03,
            "skip_margin": 0.05,
            "skip_anchors": [
                {"text": "SKIP_ITEM 寒暄问候与感谢表达通用模板", "intent": "greeting"},
            ],
            "review_anchors": [
                {"text": "RISK_ITEM 查询库存与历史单据通用模板", "task_type": "inventory", "checks": ["sources"]},
                {"text": "RISK_ITEM 多重限制条件比价核算通用模板", "task_type": "analysis", "checks": ["calculation"]},
                {"text": "RISK_ITEM 核对冲突数据来源真实记录模板", "task_type": "analysis", "checks": ["sources"]},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = Path(tmp) / "policies"
            engine = RSIEvolutionEngine(
                embedder=ControlledVectorEmbedder(),
                snapshot_dir=snap_dir,
                reflector=FakeReflector(),
                min_recall_floor=1.0,
                min_llm_saved_floor=0.70,
                min_objective_gain=0.005,
            )
            summary = engine.evolve(initial_policy, samples, max_llm_rounds=2, val_families_per_label=2, seed=7)

            # Gen-0 快照与审计日志必须存在
            self.assertTrue((snap_dir / "router_policy_gen0.json").exists())
            log_path = Path(tmp) / "rsi_evolution_log.json"
            self.assertTrue(log_path.exists())
            log_data = json.loads(log_path.read_text(encoding="utf-8"))
            self.assertIn("history", log_data)

            # 第 1 轮坏锚点必须被拒收（不得写入最终策略）
            bad_records = [h for h in summary["history"] if "r1" in h["proposal_name"]]
            self.assertTrue(bad_records, msg="round 1 record missing")
            self.assertFalse(bad_records[0]["accepted"])
            self.assertTrue(
                all("BAD_POISON" not in a["text"] for a in summary["best_policy"]["skip_anchors"])
            )

            # 第 2 轮好锚点必须晋级并落盘快照
            good_records = [h for h in summary["history"] if h["accepted"] and "r2" in h["proposal_name"]]
            self.assertTrue(good_records, msg=f"round 2 should be accepted, history={summary['history']}")
            self.assertTrue(Path(good_records[0]["snapshot_path"]).exists())
            self.assertTrue(
                any("SPECIAL_ANCHOR" in a["text"] for a in summary["best_policy"]["skip_anchors"])
            )


if __name__ == "__main__":
    unittest.main()
