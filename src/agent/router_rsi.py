"""Eval-Driven 受控自我改进引擎（RSI）—— 仅作用于语义路由策略。

核心工程纪律（防背题、防退化、可回滚、可审计）：
1. 按场景家族（family）做分层切分：rsi_train（用于反思与提案）与未见家族 rsi_val（用于泛化验卷），
   严禁将同一话术的改写同时拆进训练集和验证集，也严禁接触盲测 test 集；
2. 反背题词法守卫（Anti-Memorization Guard）：拦截照抄或近似复制训练样本的锚点提案；
3. 硬性安全准入门（Safety Gate）：
   - 风险召回率零回退（train & unseen val 均不低于下限且不劣于上一代）；
   - 未见家族一致率不退化；
   - 灰色地带 / LLM 节省率不崩盘；
   - 综合目标分必须有实质提升，否则自动拒收并回滚至上一代快照；
4. 每次演化保存不可变版本快照（router_policy_gen*.json）与完整审计日志。
"""
from __future__ import annotations

import copy
import json
import logging
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .harness import load_harness_config
from .rag.embeddings import EmbeddingProvider
from .review_policy import ReviewPolicy
from .semantic_router import _cosine_batch, _topk_mean, format_router_state_text

logger = logging.getLogger("erp_agent.router_rsi")

_NORM_RE = re.compile(r"[\s，。！？；：、“”‘’（）()\[\]{}<>《》,.;:!?'\"`~\-—_/\\]+")
_VALID_TASK_TYPES = {"default", "analysis", "order", "inventory", "supplier", "knowledge"}
_VALID_CHECKS = {"calculation", "sources", "constraints", "comparison", "artifact"}

DEFAULT_REVIEW_MARGIN_GRID = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08)
DEFAULT_SKIP_MARGIN_GRID = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08)


def _ratio(num: int, den: int, empty: float = 1.0) -> float:
    return round(num / den, 6) if den > 0 else empty


def _normalize_text(text: str) -> str:
    return _NORM_RE.sub("", (text or "").strip()).lower()


def char_bigram_jaccard(a: str, b: str) -> float:
    na = _normalize_text(a)
    nb = _normalize_text(b)
    if not na or not nb:
        return 0.0
    if len(na) < 2 or len(nb) < 2:
        return 1.0 if na == nb else 0.0
    ga = {na[i : i + 2] for i in range(len(na) - 1)}
    gb = {nb[i : i + 2] for i in range(len(nb) - 1)}
    union = ga | gb
    if not union:
        return 0.0
    return len(ga & gb) / len(union)


def passes_anti_memorization_guard(
    anchor_text: str,
    train_utterances: Sequence[str],
    existing_anchors: Sequence[str],
    *,
    max_train_jaccard: float = 0.60,
    max_existing_jaccard: float = 0.75,
) -> Tuple[bool, str]:
    """阻止照抄训练句、长度异常或与现有锚点高度重复的提案。"""
    cleaned = _normalize_text(anchor_text)
    if len(cleaned) < 8:
        return False, f"锚点过短（归一化长度 {len(cleaned)} < 8）"
    if len(cleaned) > 64:
        return False, f"锚点过长（归一化长度 {len(cleaned)} > 64）"

    for utt in train_utterances:
        nu = _normalize_text(utt)
        if not nu:
            continue
        if len(nu) >= 6 and (nu in cleaned or cleaned in nu):
            return False, f"疑似直接包含/复制训练原句：{utt[:24]}"
        jac = char_bigram_jaccard(anchor_text, utt)
        if jac >= max_train_jaccard:
            return False, f"与训练原句二元字面重合过高 (jaccard={jac:.2f} >= {max_train_jaccard:.2f})：{utt[:24]}"

    for ex in existing_anchors:
        jac = char_bigram_jaccard(anchor_text, ex)
        if jac >= max_existing_jaccard:
            return False, f"与现有锚点高度重复 (jaccard={jac:.2f} >= {max_existing_jaccard:.2f})：{ex[:24]}"

    return True, "ok"


@dataclass
class SplitMetrics:
    n: int
    tp: int
    tn: int
    fp: int
    fn: int
    agreement: float
    recall: float
    fpr: float
    llm_saved_rate: float
    zone_counts: Dict[str, int]
    min_review_margin: float
    max_skip_margin: float
    median_gap: float
    objective: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CandidateProposal:
    name: str
    rationale: str
    policy: Dict[str, Any]
    added_skip_anchors: List[Dict[str, Any]] = field(default_factory=list)
    added_review_anchors: List[Dict[str, Any]] = field(default_factory=list)
    param_changes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GateDecision:
    accepted: bool
    reason: str
    train_before: SplitMetrics
    train_after: SplitMetrics
    val_before: SplitMetrics
    val_after: SplitMetrics
    oof_cv_after: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accepted": self.accepted,
            "reason": self.reason,
            "train_before": self.train_before.to_dict(),
            "train_after": self.train_after.to_dict(),
            "val_before": self.val_before.to_dict(),
            "val_after": self.val_after.to_dict(),
            "oof_cv_after": self.oof_cv_after,
        }


@dataclass
class GenerationRecord:
    generation: int
    version: str
    parent_version: str
    accepted: bool
    proposal_name: str
    rationale: str
    diff_summary: Dict[str, Any]
    gate: GateDecision
    snapshot_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "generation": self.generation,
            "version": self.version,
            "parent_version": self.parent_version,
            "accepted": self.accepted,
            "proposal_name": self.proposal_name,
            "rationale": self.rationale,
            "diff_summary": self.diff_summary,
            "gate": self.gate.to_dict(),
            "snapshot_path": self.snapshot_path,
        }


@dataclass
class PreparedSample:
    sample_id: str
    family: str
    label: str
    rule_decision: Optional[str]
    state_payload: Optional[Dict[str, Any]]
    formatted_text: str
    latest_human: str
    query_vec: Optional[List[float]] = None


def _to_lc_messages(raw_messages: Sequence[Dict[str, Any]]):
    from langchain_core.messages import AIMessage, HumanMessage

    return [
        (HumanMessage if m.get("role") in {"human", "user"} else AIMessage)(content=str(m.get("content") or ""))
        for m in raw_messages
    ]


def split_families_train_val(
    samples: Sequence[Dict[str, Any]],
    *,
    val_families_per_label: int = 3,
    seed: int = 2026,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """按 (label, family) 分层切分，确保训练集与验证集零家族泄漏。"""
    by_label: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for s in samples:
        by_label[s["label"]][s["family"]].append(s)

    rng = random.Random(seed)
    train: List[Dict[str, Any]] = []
    val: List[Dict[str, Any]] = []
    train_fams = set()
    val_fams = set()

    for label in sorted(by_label.keys()):
        fams = sorted(by_label[label].keys())
        rng.shuffle(fams)
        take_val = min(val_families_per_label, max(1, len(fams) - 1)) if len(fams) > 1 else 0
        chosen_val = set(fams[:take_val])
        for fam in fams:
            if fam in chosen_val:
                val.extend(by_label[label][fam])
                val_fams.add(fam)
            else:
                train.extend(by_label[label][fam])
                train_fams.add(fam)

    assert train_fams.isdisjoint(val_fams), f"family leakage detected: {train_fams & val_fams}"
    return train, val


def stratified_group_kfolds(
    samples: Sequence[Dict[str, Any]],
    *,
    n_folds: int = 5,
    seed: int = 2026,
) -> List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """按 (label, family) 分层轮询分配至 n_folds 折，零家族重叠。"""
    by_label: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for s in samples:
        by_label[s["label"]][s["family"]].append(s)

    rng = random.Random(seed)
    fold_fams: List[set] = [set() for _ in range(n_folds)]
    for label in sorted(by_label.keys()):
        fams = sorted(by_label[label].keys())
        rng.shuffle(fams)
        for idx, fam in enumerate(fams):
            fold_fams[idx % n_folds].add(fam)

    folds: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = []
    for k in range(n_folds):
        val_set = fold_fams[k]
        f_train = [s for s in samples if s["family"] not in val_set]
        f_val = [s for s in samples if s["family"] in val_set]
        assert {s["family"] for s in f_train}.isdisjoint({s["family"] for s in f_val})
        folds.append((f_train, f_val))
    return folds


def prepare_samples(
    samples: Sequence[Dict[str, Any]],
    embedder: EmbeddingProvider,
    config: Optional[Dict[str, Any]] = None,
) -> List[PreparedSample]:
    """一次性预计算规则判定、上下文序列化与模糊样本向量。"""
    cfg = config if config is not None else load_harness_config()
    policy = ReviewPolicy(cfg)
    prepared: List[PreparedSample] = []
    ambig_indices: List[int] = []
    ambig_texts: List[str] = []

    for s in samples:
        raw_state = dict(s["state"])
        lc_state = dict(raw_state)
        lc_state["messages"] = _to_lc_messages(raw_state.get("messages") or [])
        latest_human = str((raw_state.get("messages") or [{}])[-1].get("content") or "")
        rule_route = policy.rule(lc_state)
        if rule_route is not None:
            decision = "review" if rule_route.decision != "skip" else "skip"
            prepared.append(
                PreparedSample(
                    sample_id=s["id"],
                    family=s["family"],
                    label=s["label"],
                    rule_decision=decision,
                    state_payload=None,
                    formatted_text="",
                    latest_human=latest_human,
                    query_vec=None,
                )
            )
        else:
            payload = json.loads(policy.input(lc_state)[-1].content)
            formatted = format_router_state_text(payload)
            idx = len(prepared)
            prepared.append(
                PreparedSample(
                    sample_id=s["id"],
                    family=s["family"],
                    label=s["label"],
                    rule_decision=None,
                    state_payload=payload,
                    formatted_text=formatted,
                    latest_human=latest_human,
                    query_vec=None,
                )
            )
            ambig_indices.append(idx)
            ambig_texts.append(formatted)

    if ambig_texts:
        vecs = embedder.embed_documents(ambig_texts)
        for idx, vec in zip(ambig_indices, vecs):
            prepared[idx].query_vec = vec

    return prepared


def _build_anchor_matrices(
    policy_dict: Dict[str, Any],
    embedder: EmbeddingProvider,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Any, Any]:
    skip_anchors = list(policy_dict.get("skip_anchors") or [])
    review_anchors = list(policy_dict.get("review_anchors") or [])
    skip_texts = [a["text"] for a in skip_anchors]
    review_texts = [a["text"] for a in review_anchors]
    all_vecs = embedder.embed_documents(skip_texts + review_texts)
    skip_vecs = all_vecs[: len(skip_texts)]
    review_vecs = all_vecs[len(skip_texts) :]
    try:
        import numpy as np

        skip_mat = np.ascontiguousarray(skip_vecs, dtype=np.float32) if skip_vecs else None
        review_mat = np.ascontiguousarray(review_vecs, dtype=np.float32) if review_vecs else None
    except Exception:
        skip_mat = skip_vecs if skip_vecs else None
        review_mat = review_vecs if review_vecs else None
    return skip_anchors, review_anchors, skip_mat, review_mat


def _compute_margin_details(
    policy_dict: Dict[str, Any],
    prepared_samples: Sequence[PreparedSample],
    embedder: EmbeddingProvider,
) -> List[Dict[str, Any]]:
    skip_anchors, review_anchors, skip_mat, review_mat = _build_anchor_matrices(policy_dict, embedder)
    top_k = max(1, int(policy_dict.get("top_k_anchors", 3)))
    details: List[Dict[str, Any]] = []
    for ps in prepared_samples:
        if ps.rule_decision is not None:
            details.append({"ps": ps, "margin": None, "s_rev": None, "s_skip": None, "top_rev": "", "top_skip": ""})
            continue
        if not ps.query_vec or skip_mat is None or review_mat is None:
            details.append({"ps": ps, "margin": 0.0, "s_rev": 0.0, "s_skip": 0.0, "top_rev": "", "top_skip": ""})
            continue
        rev_scores = _cosine_batch(ps.query_vec, review_mat)
        skip_scores = _cosine_batch(ps.query_vec, skip_mat)
        s_rev = _topk_mean(rev_scores, top_k)
        s_skip = _topk_mean(skip_scores, top_k)
        best_rev_idx = max(range(len(rev_scores)), key=lambda i: rev_scores[i]) if rev_scores else 0
        best_skip_idx = max(range(len(skip_scores)), key=lambda i: skip_scores[i]) if skip_scores else 0
        details.append(
            {
                "ps": ps,
                "margin": s_rev - s_skip,
                "s_rev": s_rev,
                "s_skip": s_skip,
                "top_rev": review_anchors[best_rev_idx].get("text", "") if review_anchors else "",
                "top_skip": skip_anchors[best_skip_idx].get("text", "") if skip_anchors else "",
            }
        )
    return details


def _score_from_margin_details(
    details: Sequence[Dict[str, Any]],
    *,
    review_margin: float,
    skip_margin: float,
    cascade_oracle: Optional[Callable[[PreparedSample], str]] = None,
) -> Tuple[SplitMetrics, List[Dict[str, Any]], List[Dict[str, Any]]]:
    tp = tn = fp = fn = 0
    n_ambig = n_grey = 0
    zones: Counter = Counter()
    rev_margins: List[float] = []
    skip_margins: List[float] = []
    errors: List[Dict[str, Any]] = []
    ambig_records: List[Dict[str, Any]] = []

    for d in details:
        ps: PreparedSample = d["ps"]
        if ps.rule_decision is not None:
            pred = ps.rule_decision
            zone = f"rule_{pred}"
        else:
            n_ambig += 1
            margin = float(d["margin"])
            if ps.label == "review":
                rev_margins.append(margin)
            else:
                skip_margins.append(margin)

            if margin >= review_margin:
                pred = "review"
                zone = "high_review"
            elif margin <= -skip_margin:
                pred = "skip"
                zone = "high_skip"
            else:
                n_grey += 1
                if cascade_oracle is not None:
                    pred = cascade_oracle(ps)
                    zone = "grey_cascade"
                else:
                    pred = "review"
                    zone = "grey_conservative"

            rec = {
                "id": ps.sample_id,
                "family": ps.family,
                "label": ps.label,
                "prediction": pred,
                "zone": zone,
                "margin": round(margin, 4),
                "score_review": round(float(d["s_rev"]), 4),
                "score_skip": round(float(d["s_skip"]), 4),
                "latest_human": ps.latest_human,
                "top_review_anchor": d["top_rev"],
                "top_skip_anchor": d["top_skip"],
            }
            ambig_records.append(rec)
            if pred != ps.label:
                errors.append(rec)

        zones[zone] += 1
        if ps.label == "review" and pred == "review":
            tp += 1
        elif ps.label == "skip" and pred == "skip":
            tn += 1
        elif ps.label == "skip" and pred == "review":
            fp += 1
        else:
            fn += 1

    n = len(details)
    agreement = _ratio(tp + tn, n, empty=1.0)
    recall = _ratio(tp, tp + fn, empty=1.0)
    fpr = _ratio(fp, fp + tn, empty=0.0)
    llm_saved_rate = _ratio(n_ambig - n_grey, n_ambig, empty=1.0)

    min_rev = round(min(rev_margins), 4) if rev_margins else 0.0
    max_skip = round(max(skip_margins), 4) if skip_margins else 0.0
    if rev_margins and skip_margins:
        median_gap = round(statistics.median(rev_margins) - statistics.median(skip_margins), 4)
    else:
        median_gap = 0.0

    objective = round(
        agreement
        + 0.05 * llm_saved_rate
        + 0.15 * max(0.0, min(0.5, median_gap))
        - 2.5 * (1.0 - recall),
        6,
    )

    metrics = SplitMetrics(
        n=n,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        agreement=agreement,
        recall=recall,
        fpr=fpr,
        llm_saved_rate=llm_saved_rate,
        zone_counts=dict(zones),
        min_review_margin=min_rev,
        max_skip_margin=max_skip,
        median_gap=median_gap,
        objective=objective,
    )
    return metrics, errors, ambig_records


def evaluate_policy_fast(
    policy_dict: Dict[str, Any],
    prepared_samples: Sequence[PreparedSample],
    embedder: EmbeddingProvider,
    *,
    cascade_oracle: Optional[Callable[[PreparedSample], str]] = None,
) -> Tuple[SplitMetrics, List[Dict[str, Any]]]:
    """向量化快速评测一个策略在给定样本切片上的纯语义/级联表现。"""
    details = _compute_margin_details(policy_dict, prepared_samples, embedder)
    metrics, errors, _ = _score_from_margin_details(
        details,
        review_margin=float(policy_dict.get("review_margin", 0.03)),
        skip_margin=float(policy_dict.get("skip_margin", 0.05)),
        cascade_oracle=cascade_oracle,
    )
    return metrics, errors


def check_safety_gate(
    *,
    train_before: SplitMetrics,
    train_after: SplitMetrics,
    val_before: SplitMetrics,
    val_after: SplitMetrics,
    min_recall_floor: float = 0.95,
    min_llm_saved_floor: float = 0.70,
    min_objective_gain: float = 0.005,
    oof_cv_after: Optional[Dict[str, Any]] = None,
) -> GateDecision:
    """硬性安全准入门：拦截召回回退、泛化退化、成本崩盘与无效微调。"""
    req_train_recall = max(min_recall_floor, train_before.recall)
    if train_after.recall < req_train_recall:
        return GateDecision(
            accepted=False,
            reason=f"REJECT: 训练集风险召回率回退 ({train_after.recall:.4f} < {req_train_recall:.4f})",
            train_before=train_before,
            train_after=train_after,
            val_before=val_before,
            val_after=val_after,
            oof_cv_after=oof_cv_after,
        )

    req_val_recall = max(min_recall_floor, val_before.recall)
    if val_after.recall < req_val_recall:
        return GateDecision(
            accepted=False,
            reason=f"REJECT: 未见验证集风险召回率回退 ({val_after.recall:.4f} < {req_val_recall:.4f})",
            train_before=train_before,
            train_after=train_after,
            val_before=val_before,
            val_after=val_after,
            oof_cv_after=oof_cv_after,
        )

    if val_after.agreement < val_before.agreement:
        return GateDecision(
            accepted=False,
            reason=f"REJECT: 未见验证集一致率退化 ({val_after.agreement:.4f} < {val_before.agreement:.4f})",
            train_before=train_before,
            train_after=train_after,
            val_before=val_before,
            val_after=val_after,
            oof_cv_after=oof_cv_after,
        )

    if train_after.agreement < train_before.agreement:
        return GateDecision(
            accepted=False,
            reason=f"REJECT: 训练集一致率退化 ({train_after.agreement:.4f} < {train_before.agreement:.4f})",
            train_before=train_before,
            train_after=train_after,
            val_before=val_before,
            val_after=val_after,
            oof_cv_after=oof_cv_after,
        )

    if train_after.llm_saved_rate < min_llm_saved_floor or val_after.llm_saved_rate < min_llm_saved_floor:
        return GateDecision(
            accepted=False,
            reason=(
                f"REJECT: 灰色地带过大导致 LLM 节省率跌破下限 {min_llm_saved_floor:.2f} "
                f"(train={train_after.llm_saved_rate:.3f}, val={val_after.llm_saved_rate:.3f})"
            ),
            train_before=train_before,
            train_after=train_after,
            val_before=val_before,
            val_after=val_after,
            oof_cv_after=oof_cv_after,
        )

    train_gain = round(train_after.objective - train_before.objective, 6)
    val_gain = round(val_after.objective - val_before.objective, 6)
    if train_gain >= min_objective_gain or (val_gain >= min_objective_gain and train_after.agreement >= train_before.agreement):
        return GateDecision(
            accepted=True,
            reason=(
                f"ACCEPT: 安全门全部通过 "
                f"(train_obj {train_before.objective:.4f}→{train_after.objective:.4f}, "
                f"val_obj {val_before.objective:.4f}→{val_after.objective:.4f})"
            ),
            train_before=train_before,
            train_after=train_after,
            val_before=val_before,
            val_after=val_after,
            oof_cv_after=oof_cv_after,
        )

    return GateDecision(
        accepted=False,
        reason=(
            f"REJECT: 综合目标分提升不足 {min_objective_gain:.4f} "
            f"(train_gain={train_gain:+.4f}, val_gain={val_gain:+.4f})"
        ),
        train_before=train_before,
        train_after=train_after,
        val_before=val_before,
        val_after=val_after,
        oof_cv_after=oof_cv_after,
    )


def _sanitize_anchor_proposal(raw: Dict[str, Any]) -> Dict[str, Any]:
    rationale = str(raw.get("rationale") or "基于训练集误判与边界样本生成的泛化语义锚点").strip()[:300]
    add_skip: List[Dict[str, Any]] = []
    for item in raw.get("add_skip_anchors") or []:
        if isinstance(item, dict) and item.get("text"):
            add_skip.append(
                {
                    "text": str(item["text"]).strip(),
                    "intent": str(item.get("intent") or "rsi_generalized_skip").strip()[:48],
                }
            )
    add_review: List[Dict[str, Any]] = []
    for item in raw.get("add_review_anchors") or []:
        if isinstance(item, dict) and item.get("text"):
            task = str(item.get("task_type") or "default").strip()
            if task not in _VALID_TASK_TYPES:
                task = "default"
            checks = [str(c) for c in (item.get("checks") or []) if str(c) in _VALID_CHECKS][:5]
            add_review.append(
                {
                    "text": str(item["text"]).strip(),
                    "task_type": task,
                    "checks": checks,
                }
            )
    return {
        "rationale": rationale,
        "add_skip_anchors": add_skip[:3],
        "add_review_anchors": add_review[:3],
    }


class OpenAICompatAnchorReflector:
    """使用轻量 LLM 反思训练集错题与低裕度边界，提出泛化候选锚点。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.timeout = float(timeout)

    @property
    def is_available(self) -> bool:
        return bool(self.base_url and self.api_key and self.model_name)

    def _build_messages(
        self,
        *,
        policy_dict: Dict[str, Any],
        train_errors: Sequence[Dict[str, Any]],
        borderline_samples: Sequence[Dict[str, Any]],
        round_idx: int,
    ) -> List[Dict[str, str]]:
        system_prompt = (
            "你是企业级 ERP Agent 语义路由器的架构优化专家（RSI 反思器）。"
            "你的任务是分析训练集上的误判或低置信边界样本，总结背后缺失的**抽象意图类别**，"
            "并提出 1~3 条高度泛化、可复用的中文原型锚点句（每条 12~32 字）。\n"
            "严格约束：\n"
            "1. 严禁照抄或改写错误样本里的原句、具体数字、英文单词（如具体零件号、金额、单词名）。\n"
            "2. 必须写成通用意图模板（例如：'将外文词汇或短句翻译改写为更礼貌得体的中文表达'、'解释业务术语概念而不查询真实数据'）。\n"
            "3. 不要与现有锚点重复；不要破坏高风险业务（查库存/计算/比价/订单/承接上文任务）的审查召回率。\n"
            "4. 仅返回严格 JSON 对象，格式：\n"
            '{"rationale": "一句简短错因归纳", '
            '"add_skip_anchors": [{"text": "...", "intent": "short_snake_name"}], '
            '"add_review_anchors": [{"text": "...", "task_type": "default|analysis|order|inventory|supplier|knowledge", "checks": ["sources|constraints|calculation|comparison|artifact"]}]}'
        )
        payload = {
            "round": round_idx,
            "current_top_k": policy_dict.get("top_k_anchors"),
            "current_margins": {
                "review_margin": policy_dict.get("review_margin"),
                "skip_margin": policy_dict.get("skip_margin"),
            },
            "existing_skip_anchors": [a["text"] for a in policy_dict.get("skip_anchors", [])],
            "existing_review_anchors": [a["text"] for a in policy_dict.get("review_anchors", [])],
            "train_errors": [
                {
                    "expected": e["label"],
                    "predicted": e["prediction"],
                    "zone": e["zone"],
                    "margin": e["margin"],
                    "text": e["latest_human"],
                    "closest_review": e.get("top_review_anchor", ""),
                    "closest_skip": e.get("top_skip_anchor", ""),
                }
                for e in list(train_errors)[:8]
            ],
            "borderline_train_samples": [
                {
                    "expected": b["label"],
                    "predicted": b["prediction"],
                    "zone": b["zone"],
                    "margin": b["margin"],
                    "text": b["latest_human"],
                }
                for b in list(borderline_samples)[:5]
            ],
        }
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]

    def _parse_json(self, raw: str) -> Dict[str, Any]:
        text = (raw or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
            text = re.sub(r"\s*```$", "", text)
        data = json.loads(text)
        return _sanitize_anchor_proposal(data)

    def propose(
        self,
        *,
        policy_dict: Dict[str, Any],
        train_errors: Sequence[Dict[str, Any]],
        borderline_samples: Sequence[Dict[str, Any]],
        round_idx: int,
    ) -> Dict[str, Any]:
        import httpx

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model_name,
            "messages": self._build_messages(
                policy_dict=policy_dict,
                train_errors=train_errors,
                borderline_samples=borderline_samples,
                round_idx=round_idx,
            ),
            "temperature": 0.2,
            "max_tokens": 500,
            "response_format": {"type": "json_object"},
        }
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=body)
                    if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                        time.sleep(1.0 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    content = resp.json()["choices"][0]["message"]["content"]
                return self._parse_json(content)
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadTimeout, json.JSONDecodeError, KeyError) as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc


def calibrate_margins_oof(
    policy_dict: Dict[str, Any],
    dev_samples: Sequence[Dict[str, Any]],
    prepared_by_id: Dict[str, PreparedSample],
    embedder: EmbeddingProvider,
    *,
    n_folds: int = 5,
    seed: int = 2026,
    review_grid: Sequence[float] = DEFAULT_REVIEW_MARGIN_GRID,
    skip_grid: Sequence[float] = DEFAULT_SKIP_MARGIN_GRID,
    min_oof_llm_saved: float = 0.75,
) -> Dict[str, Any]:
    """在固定锚点集上做 5 折分层分组折外（OOF）阈值校准。"""
    folds = stratified_group_kfolds(dev_samples, n_folds=n_folds, seed=seed)
    all_prepared = [prepared_by_id[s["id"]] for s in dev_samples]
    details_by_id = {
        d["ps"].sample_id: d
        for d in _compute_margin_details(policy_dict, all_prepared, embedder)
    }

    candidates: List[Dict[str, Any]] = []
    for rm in review_grid:
        for sm in skip_grid:
            agg_tp = agg_tn = agg_fp = agg_fn = 0
            agg_ambig = agg_grey = 0
            high_skip_fn = 0
            fold_agreements: List[float] = []

            for _, f_val in folds:
                f_details = [details_by_id[s["id"]] for s in f_val]
                fm, _, ambig_recs = _score_from_margin_details(f_details, review_margin=rm, skip_margin=sm)
                agg_tp += fm.tp
                agg_tn += fm.tn
                agg_fp += fm.fp
                agg_fn += fm.fn
                f_amb = len(ambig_recs)
                f_grey = sum(1 for r in ambig_recs if r["zone"] == "grey_conservative")
                agg_ambig += f_amb
                agg_grey += f_grey
                high_skip_fn += sum(1 for r in ambig_recs if r["label"] == "review" and r["zone"] == "high_skip")
                fold_agreements.append(fm.agreement)

            oof_n = agg_tp + agg_tn + agg_fp + agg_fn
            oof_agreement = _ratio(agg_tp + agg_tn, oof_n, empty=1.0)
            oof_recall = _ratio(agg_tp, agg_tp + agg_fn, empty=1.0)
            oof_fpr = _ratio(agg_fp, agg_fp + agg_tn, empty=0.0)
            oof_llm_saved = _ratio(agg_ambig - agg_grey, agg_ambig, empty=1.0)

            candidates.append(
                {
                    "review_margin": rm,
                    "skip_margin": sm,
                    "oof_agreement": oof_agreement,
                    "oof_recall": oof_recall,
                    "oof_fpr": oof_fpr,
                    "oof_llm_saved_rate": oof_llm_saved,
                    "high_skip_fn": high_skip_fn,
                    "fold_agreements": fold_agreements,
                    "feasible": (high_skip_fn == 0 and oof_llm_saved >= min_oof_llm_saved),
                }
            )

    # 优先选 high_skip_fn == 0 且 llm_saved >= min_oof_llm_saved 的候选；
    # 在此集合中优先最大化 oof_agreement，其次 oof_recall，其次 oof_llm_saved_rate，
    # 再次选择较稳健的阈值（避免极端贴边值）
    feasible = [c for c in candidates if c["feasible"]]
    pool = feasible if feasible else [c for c in candidates if c["high_skip_fn"] == 0] or candidates
    best = max(
        pool,
        key=lambda c: (
            c["oof_agreement"],
            c["oof_recall"],
            c["oof_llm_saved_rate"],
            -(abs(c["review_margin"] - 0.03) + abs(c["skip_margin"] - 0.03)),
        ),
    )
    return {
        "n_folds": n_folds,
        "best": best,
        "top5": sorted(
            pool,
            key=lambda c: (c["oof_agreement"], c["oof_recall"], c["oof_llm_saved_rate"]),
            reverse=True,
        )[:5],
    }


def _policy_diff_summary(parent: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    parent_skip = {a["text"] for a in parent.get("skip_anchors", [])}
    parent_rev = {a["text"] for a in parent.get("review_anchors", [])}
    added_skip = [a["text"] for a in candidate.get("skip_anchors", []) if a["text"] not in parent_skip]
    added_rev = [a["text"] for a in candidate.get("review_anchors", []) if a["text"] not in parent_rev]
    params: Dict[str, Any] = {}
    for key in ("top_k_anchors", "review_margin", "skip_margin"):
        if parent.get(key) != candidate.get(key):
            params[key] = {"from": parent.get(key), "to": candidate.get(key)}
    return {
        "added_skip_anchors": added_skip,
        "added_review_anchors": added_rev,
        "param_changes": params,
    }


class RSIEvolutionEngine:
    """Eval-Driven 受控自我改进引擎：结构搜索 → LLM 反思提案 → OOF 阈值校准。"""

    def __init__(
        self,
        *,
        embedder: EmbeddingProvider,
        snapshot_dir: Path,
        reflector: Optional[Any] = None,
        min_recall_floor: float = 0.95,
        min_llm_saved_floor: float = 0.70,
        min_objective_gain: float = 0.005,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.embedder = embedder
        self.snapshot_dir = Path(snapshot_dir)
        self.reflector = reflector
        self.min_recall_floor = min_recall_floor
        self.min_llm_saved_floor = min_llm_saved_floor
        self.min_objective_gain = min_objective_gain
        self.config = config if config is not None else load_harness_config()

    def _save_snapshot(self, filename: str, policy_dict: Dict[str, Any]) -> str:
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = self.snapshot_dir / filename
        path.write_text(json.dumps(policy_dict, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(path)

    def _eval_pair(
        self,
        policy_dict: Dict[str, Any],
        train_prep: Sequence[PreparedSample],
        val_prep: Sequence[PreparedSample],
    ) -> Tuple[SplitMetrics, List[Dict[str, Any]], SplitMetrics, List[Dict[str, Any]]]:
        t_m, t_err = evaluate_policy_fast(policy_dict, train_prep, self.embedder)
        v_m, v_err = evaluate_policy_fast(policy_dict, val_prep, self.embedder)
        return t_m, t_err, v_m, v_err

    def _borderline_train_samples(
        self,
        policy_dict: Dict[str, Any],
        train_prep: Sequence[PreparedSample],
        limit: int = 3,
    ) -> List[Dict[str, Any]]:
        details = _compute_margin_details(policy_dict, train_prep, self.embedder)
        _, _, ambig_recs = _score_from_margin_details(
            details,
            review_margin=float(policy_dict.get("review_margin", 0.03)),
            skip_margin=float(policy_dict.get("skip_margin", 0.05)),
        )
        # 选择 |margin| 最小且尚未明显出错的边界样本，辅助低错误率时提升间隔
        ambig_sorted = sorted(ambig_recs, key=lambda r: abs(r["margin"]))
        return ambig_sorted[:limit]

    def evolve(
        self,
        initial_policy: Dict[str, Any],
        dev_samples: Sequence[Dict[str, Any]],
        *,
        max_llm_rounds: int = 2,
        val_families_per_label: int = 3,
        seed: int = 2026,
    ) -> Dict[str, Any]:
        # 硬性防泄漏断言：绝不允许将 test 样本送入 RSI 演化
        assert all(s.get("split", "dev") == "dev" for s in dev_samples), "RSI MUST only run on dev split!"

        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        current_policy = copy.deepcopy(initial_policy)
        gen0_path = self._save_snapshot("router_policy_gen0.json", current_policy)
        gen_counter = 0

        train_samples, val_samples = split_families_train_val(
            dev_samples, val_families_per_label=val_families_per_label, seed=seed
        )
        train_prep = prepare_samples(train_samples, self.embedder, self.config)
        val_prep = prepare_samples(val_samples, self.embedder, self.config)
        prepared_by_id = {ps.sample_id: ps for ps in list(train_prep) + list(val_prep)}
        train_utterances = [ps.latest_human for ps in train_prep if ps.latest_human]

        history: List[GenerationRecord] = []
        anti_mem_rejections: List[Dict[str, Any]] = []

        # === Phase 1: 结构搜索 (top_k_anchors) ===
        t_cur, t_err, v_cur, _ = self._eval_pair(current_policy, train_prep, val_prep)
        cur_k = int(current_policy.get("top_k_anchors", 3))
        struct_candidates: List[Tuple[CandidateProposal, GateDecision]] = []
        for k in (1, 2, 3):
            if k == cur_k:
                continue
            cand_pol = copy.deepcopy(current_policy)
            cand_pol["top_k_anchors"] = k
            t_after, _, v_after, _ = self._eval_pair(cand_pol, train_prep, val_prep)
            gate = check_safety_gate(
                train_before=t_cur,
                train_after=t_after,
                val_before=v_cur,
                val_after=v_after,
                min_recall_floor=self.min_recall_floor,
                min_llm_saved_floor=self.min_llm_saved_floor,
                min_objective_gain=self.min_objective_gain,
            )
            prop = CandidateProposal(
                name=f"structure_topk_{k}",
                rationale=f"将 top_k_anchors 从 {cur_k} 调整为 {k}，检验是否消除孤立意图被无关锚点平均稀释",
                policy=cand_pol,
                param_changes={"top_k_anchors": {"from": cur_k, "to": k}},
            )
            struct_candidates.append((prop, gate))

        accepted_struct = [(p, g) for p, g in struct_candidates if g.accepted]
        if accepted_struct:
            best_prop, best_gate = max(
                accepted_struct, key=lambda pair: (pair[1].val_after.objective, pair[1].train_after.objective)
            )
            gen_counter += 1
            parent_ver = str(current_policy.get("version", "gen0-seed"))
            new_ver = f"gen{gen_counter}-{best_prop.name}"
            best_prop.policy["version"] = new_ver
            best_prop.policy["description"] = f"RSI {new_ver}: {best_prop.rationale}"
            snap = self._save_snapshot(f"router_policy_gen{gen_counter}.json", best_prop.policy)
            history.append(
                GenerationRecord(
                    generation=gen_counter,
                    version=new_ver,
                    parent_version=parent_ver,
                    accepted=True,
                    proposal_name=best_prop.name,
                    rationale=best_prop.rationale,
                    diff_summary=_policy_diff_summary(current_policy, best_prop.policy),
                    gate=best_gate,
                    snapshot_path=snap,
                )
            )
            current_policy = best_prop.policy
        elif struct_candidates:
            best_prop, best_gate = max(
                struct_candidates, key=lambda pair: (pair[1].val_after.objective, pair[1].train_after.objective)
            )
            parent_ver = str(current_policy.get("version", "gen0-seed"))
            history.append(
                GenerationRecord(
                    generation=gen_counter + 1,
                    version=f"rejected-{best_prop.name}",
                    parent_version=parent_ver,
                    accepted=False,
                    proposal_name=best_prop.name,
                    rationale=best_prop.rationale,
                    diff_summary=_policy_diff_summary(current_policy, best_prop.policy),
                    gate=best_gate,
                    snapshot_path=None,
                )
            )

        # === Phase 2: 迭代 LLM 反思提案 ===
        if self.reflector is not None and getattr(self.reflector, "is_available", True):
            for round_idx in range(1, max_llm_rounds + 1):
                t_cur, t_err, v_cur, _ = self._eval_pair(current_policy, train_prep, val_prep)
                borderline = self._borderline_train_samples(current_policy, train_prep, limit=3) if len(t_err) < 3 else []
                try:
                    raw_proposal = self.reflector.propose(
                        policy_dict=current_policy,
                        train_errors=t_err,
                        borderline_samples=borderline,
                        round_idx=round_idx,
                    )
                except Exception as exc:
                    logger.warning("RSI reflector round %d failed: %s", round_idx, exc)
                    continue

                sanitized = _sanitize_anchor_proposal(raw_proposal)
                existing_texts = [a["text"] for a in current_policy.get("skip_anchors", [])] + [
                    a["text"] for a in current_policy.get("review_anchors", [])
                ]

                valid_skip: List[Dict[str, Any]] = []
                valid_rev: List[Dict[str, Any]] = []
                for a in sanitized["add_skip_anchors"]:
                    ok, reason = passes_anti_memorization_guard(a["text"], train_utterances, existing_texts)
                    if ok:
                        valid_skip.append(a)
                        existing_texts.append(a["text"])
                    else:
                        anti_mem_rejections.append({"round": round_idx, "side": "skip", "text": a["text"], "reason": reason})

                for a in sanitized["add_review_anchors"]:
                    ok, reason = passes_anti_memorization_guard(a["text"], train_utterances, existing_texts)
                    if ok:
                        valid_rev.append(a)
                        existing_texts.append(a["text"])
                    else:
                        anti_mem_rejections.append({"round": round_idx, "side": "review", "text": a["text"], "reason": reason})

                round_candidates: List[CandidateProposal] = []
                for i, a in enumerate(valid_skip, 1):
                    p = copy.deepcopy(current_policy)
                    p.setdefault("skip_anchors", []).append(a)
                    round_candidates.append(
                        CandidateProposal(
                            name=f"llm_r{round_idx}_skip{i}",
                            rationale=sanitized["rationale"],
                            policy=p,
                            added_skip_anchors=[a],
                        )
                    )
                for i, a in enumerate(valid_rev, 1):
                    p = copy.deepcopy(current_policy)
                    p.setdefault("review_anchors", []).append(a)
                    round_candidates.append(
                        CandidateProposal(
                            name=f"llm_r{round_idx}_rev{i}",
                            rationale=sanitized["rationale"],
                            policy=p,
                            added_review_anchors=[a],
                        )
                    )
                if len(valid_skip) + len(valid_rev) > 1:
                    p = copy.deepcopy(current_policy)
                    p.setdefault("skip_anchors", []).extend(valid_skip)
                    p.setdefault("review_anchors", []).extend(valid_rev)
                    round_candidates.append(
                        CandidateProposal(
                            name=f"llm_r{round_idx}_combined",
                            rationale=sanitized["rationale"],
                            policy=p,
                            added_skip_anchors=list(valid_skip),
                            added_review_anchors=list(valid_rev),
                        )
                    )

                if not round_candidates:
                    continue

                evaluated: List[Tuple[CandidateProposal, GateDecision]] = []
                for prop in round_candidates:
                    t_after, _, v_after, _ = self._eval_pair(prop.policy, train_prep, val_prep)
                    gate = check_safety_gate(
                        train_before=t_cur,
                        train_after=t_after,
                        val_before=v_cur,
                        val_after=v_after,
                        min_recall_floor=self.min_recall_floor,
                        min_llm_saved_floor=self.min_llm_saved_floor,
                        min_objective_gain=self.min_objective_gain,
                    )
                    evaluated.append((prop, gate))

                passing = [(p, g) for p, g in evaluated if g.accepted]
                parent_ver = str(current_policy.get("version", "gen0-seed"))
                if passing:
                    best_prop, best_gate = max(
                        passing, key=lambda pair: (pair[1].val_after.objective, pair[1].train_after.objective)
                    )
                    gen_counter += 1
                    new_ver = f"gen{gen_counter}-{best_prop.name}"
                    best_prop.policy["version"] = new_ver
                    best_prop.policy["description"] = f"RSI {new_ver}: {best_prop.rationale}"
                    snap = self._save_snapshot(f"router_policy_gen{gen_counter}.json", best_prop.policy)
                    history.append(
                        GenerationRecord(
                            generation=gen_counter,
                            version=new_ver,
                            parent_version=parent_ver,
                            accepted=True,
                            proposal_name=best_prop.name,
                            rationale=best_prop.rationale,
                            diff_summary=_policy_diff_summary(current_policy, best_prop.policy),
                            gate=best_gate,
                            snapshot_path=snap,
                        )
                    )
                    current_policy = best_prop.policy
                else:
                    best_prop, best_gate = max(
                        evaluated, key=lambda pair: (pair[1].val_after.objective, pair[1].train_after.objective)
                    )
                    history.append(
                        GenerationRecord(
                            generation=gen_counter + 1,
                            version=f"rejected-{best_prop.name}",
                            parent_version=parent_ver,
                            accepted=False,
                            proposal_name=best_prop.name,
                            rationale=best_prop.rationale,
                            diff_summary=_policy_diff_summary(current_policy, best_prop.policy),
                            gate=best_gate,
                            snapshot_path=None,
                        )
                    )

        # === Phase 3: 5 折分层分组折外（OOF）阈值校准 ===
        oof_cv = calibrate_margins_oof(
            current_policy, dev_samples, prepared_by_id, self.embedder, n_folds=5, seed=seed
        )
        best_oof = oof_cv["best"]
        new_rm = float(best_oof["review_margin"])
        new_sm = float(best_oof["skip_margin"])
        if new_rm != float(current_policy.get("review_margin", 0.03)) or new_sm != float(
            current_policy.get("skip_margin", 0.05)
        ):
            t_cur, _, v_cur, _ = self._eval_pair(current_policy, train_prep, val_prep)
            cal_pol = copy.deepcopy(current_policy)
            cal_pol["review_margin"] = new_rm
            cal_pol["skip_margin"] = new_sm
            t_after, _, v_after, _ = self._eval_pair(cal_pol, train_prep, val_prep)
            gate = check_safety_gate(
                train_before=t_cur,
                train_after=t_after,
                val_before=v_cur,
                val_after=v_after,
                min_recall_floor=self.min_recall_floor,
                min_llm_saved_floor=self.min_llm_saved_floor,
                min_objective_gain=self.min_objective_gain,
                oof_cv_after=oof_cv,
            )
            parent_ver = str(current_policy.get("version", "gen0-seed"))
            rationale = (
                f"5 折分层分组折外阈值校准：review_margin={new_rm}, skip_margin={new_sm} "
                f"(OOF agree={best_oof['oof_agreement']:.4f}, recall={best_oof['oof_recall']:.4f}, "
                f"high_skip_fn={best_oof['high_skip_fn']})"
            )
            if gate.accepted:
                gen_counter += 1
                new_ver = f"gen{gen_counter}-oof_margin_cal"
                cal_pol["version"] = new_ver
                cal_pol["description"] = f"RSI {new_ver}: {rationale}"
                snap = self._save_snapshot(f"router_policy_gen{gen_counter}.json", cal_pol)
                history.append(
                    GenerationRecord(
                        generation=gen_counter,
                        version=new_ver,
                        parent_version=parent_ver,
                        accepted=True,
                        proposal_name="oof_margin_cal",
                        rationale=rationale,
                        diff_summary=_policy_diff_summary(current_policy, cal_pol),
                        gate=gate,
                        snapshot_path=snap,
                    )
                )
                current_policy = cal_pol
            else:
                history.append(
                    GenerationRecord(
                        generation=gen_counter + 1,
                        version="rejected-oof_margin_cal",
                        parent_version=parent_ver,
                        accepted=False,
                        proposal_name="oof_margin_cal",
                        rationale=rationale,
                        diff_summary=_policy_diff_summary(current_policy, cal_pol),
                        gate=gate,
                        snapshot_path=None,
                    )
                )

        summary = {
            "best_version": current_policy.get("version", "gen0-seed"),
            "gen0_snapshot": gen0_path,
            "train_families": sorted({s["family"] for s in train_samples}),
            "val_families": sorted({s["family"] for s in val_samples}),
            "train_count": len(train_samples),
            "val_count": len(val_samples),
            "oof_cv": oof_cv,
            "anti_memorization_rejections": anti_mem_rejections,
            "history": [rec.to_dict() for rec in history],
            "best_policy": current_policy,
        }

        log_path = self.snapshot_dir.parent / "rsi_evolution_log.json"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_data = {k: v for k, v in summary.items() if k != "best_policy"}
        log_path.write_text(json.dumps(log_data, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
