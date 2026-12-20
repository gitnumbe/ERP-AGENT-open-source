"""Agentic Multi-Hop Query 拆解器（支持确定性启发式拆解与可选轻量 LLM 拆解）。

解决复合采购问答的“Top-K 坑位挤占”问题：
例如一句同时问“审批门槛 + 刹车片高温摩擦系数 + B 级逾期违约金”的长查询，
单次检索容易被某 1~2 个话题占满 Top-5 导致第 3 条关键证据漏召回。
本模块仅对检测到包含多个独立业务维度的复合查询进行拆解，简单单跳查询原样透传（零额外开销）。
"""
from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

from .config import RAGConfig

logger = logging.getLogger("erp_agent.rag")

# 采购领域独立业务意图桶（跨 2 个及以上维度才触发多跳拆解，避免误拆单跳长问句）
_INTENT_BUCKETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("approval", ("审批", "会签", "签批", "双签", "比价", "紧急采购", "采购委员会", "额度", "拆单", "绿灯", "免检")),
    ("spec", ("摩擦系数", "破断载荷", "抗拉", "硬度", "公差", "盐雾", "耐压", "防水", "ip67", "暗电流", "cca", "冷热冲击", "起雾", "游隙", "国标", "aql", "抽检", "跳动", "镀铬")),
    ("contract", ("违约金", "逾期", "账期", "月结", "定金", "质保", "保证金", "返利", "单方解除", "解约", "交期", "交货期", "备件供应")),
    ("quality_sop", ("scar", "8d", "mrb", "让步接收", "特采", "换货", "退货", "复检", "开模", "试模", "ppap", "模具", "黑名单", "回扣", "行贿", "索赔", "权重", "绩效")),
)

# 实体与限定条件提取（用于在拆分后的子查询间传递共享主语，防止子查询丢失“B 级 / A 级 / 零件型号 / 2026”约束）
_PART_CODE_RE = re.compile(r"\b[A-Z]{2,5}-[A-Z0-9]{2,6}(?:-[A-Z0-9]{2,6})?\b")
_TIER_RE = re.compile(r"(?:[ABCabc]\s*/\s*[BCbc]\s*级|[ABCDabcd]\s*级(?:战略|核心|常规|新准入)?(?:供应商|供方|战略商)?|新准入(?:的)?\s*[BCbc]\s*级(?:供应商|供方)?)")
_YEAR_RE = re.compile(r"(?:202[4-9]\s*年?(?:现行|最新|规定|制度|旧版)?|现行(?:最新)?(?:制度|规定))")
_AMOUNT_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:万元|万|元)")

_CLAUSE_SPLIT_RE = re.compile(r"[？?；;！!]+|(?<=[^0-9])、|(?:\s*(?:以及|并且|另外|同时|还有|而且|，除了|，如果|，按|，该)\s*)")
_QUESTION_HINT_RE = re.compile(r"(?:多少|几|哪|什么|怎么|如何|能否|是否|要走|要求|标准|底线|比例|天数|年限|上限|权重|倍数|规定|流程|责任|罚|赔|扣)")


def _matched_buckets(text: str) -> set[str]:
    lowered = text.lower()
    found: set[str] = set()
    for name, keywords in _INTENT_BUCKETS:
        if any(kw in lowered for kw in keywords):
            found.add(name)
    return found


def _extract_shared_anchors(query: str) -> dict[str, str]:
    """抽取问题中的全局实体锚点（型号、供应商等级、年份、金额）。"""
    parts = list(dict.fromkeys(_PART_CODE_RE.findall(query)))
    tiers = list(dict.fromkeys(m.group(0).strip() for m in _TIER_RE.finditer(query)))
    years = list(dict.fromkeys(m.group(0).strip() for m in _YEAR_RE.finditer(query)))
    amounts = list(dict.fromkeys(m.group(0).strip() for m in _AMOUNT_RE.finditer(query)))
    return {
        "part": " ".join(parts[:2]),
        "tier": tiers[0] if tiers else "",
        "year": years[0] if years else "",
        "amount": amounts[0] if amounts else "",
    }


def _attach_anchors(clause: str, anchors: dict[str, str]) -> str:
    """按子句所属意图按需补齐缺失的共享主语，避免无关锚点污染子查询。"""
    buckets = _matched_buckets(clause)
    prefixes: list[str] = []

    if "spec" in buckets and anchors["part"] and anchors["part"] not in clause:
        prefixes.append(anchors["part"])

    if ("contract" in buckets or "approval" in buckets) and anchors["tier"]:
        if not _TIER_RE.search(clause):
            prefixes.append(anchors["tier"])

    if "approval" in buckets:
        if anchors["year"] and anchors["year"] not in clause:
            prefixes.append(anchors["year"])
        if anchors["amount"] and anchors["amount"] not in clause:
            prefixes.append(anchors["amount"])

    if not prefixes:
        return clause
    return f"{' '.join(prefixes)} {clause}".strip()


class QueryDecomposer(ABC):
    """查询拆解器统一接口。"""

    mode: str = "none"

    @property
    def is_enabled(self) -> bool:
        return False

    @abstractmethod
    def decompose(self, query: str, *, max_sub_queries: int = 3) -> List[str]:
        """返回拆解后的子查询列表。单跳查询返回 [query]。"""


class NullQueryDecomposer(QueryDecomposer):
    mode = "none"

    @property
    def is_enabled(self) -> bool:
        return False

    def decompose(self, query: str, *, max_sub_queries: int = 3) -> List[str]:
        return [query] if query else []


class HeuristicQueryDecomposer(QueryDecomposer):
    """零延迟确定性多跳查询拆解器。

    触发条件（严格克制，防止把单跳简单查询乱拆）：
    - 查询长度 >= 28 字符，且命中 >= 2 个独立业务意图桶（或包含 >= 2 个问号子句）；
    - 拆出的有效子问句 >= 2 条。
    """

    mode = "heuristic"

    @property
    def is_enabled(self) -> bool:
        return True

    def decompose(self, query: str, *, max_sub_queries: int = 3) -> List[str]:
        cleaned = (query or "").strip()
        if not cleaned:
            return []

        buckets = _matched_buckets(cleaned)
        qmark_count = cleaned.count("？") + cleaned.count("?")

        # 简单单跳查询或库外无关查询不拆解（零额外开销，不影响拒答精度）
        if len(cleaned) < 28 or (len(buckets) < 2 and qmark_count < 2):
            return [cleaned]

        anchors = _extract_shared_anchors(cleaned)

        # 按标点与并列连词切分候选子句，再将纯背景铺垫句与紧随的第一个提问句粘连
        raw_parts = [p.strip(" ，,。：:") for p in _CLAUSE_SPLIT_RE.split(cleaned) if p and p.strip(" ，,。：:")]
        # 对含“，...？”的长子句按逗号二次细分，仅在两侧都带明显问句或独立意图桶时拆开
        expanded_parts: list[str] = []
        for part in raw_parts:
            sub_commas = [s.strip(" ，,。：:") for s in re.split(r"[，,]", part) if s.strip(" ，,。：:")]
            if len(sub_commas) >= 2:
                buf = sub_commas[0]
                for seg in sub_commas[1:]:
                    buf_has_q = bool(_QUESTION_HINT_RE.search(buf))
                    seg_has_q = bool(_QUESTION_HINT_RE.search(seg))
                    buf_b = _matched_buckets(buf)
                    seg_b = _matched_buckets(seg)
                    if buf_has_q and (seg_has_q or (seg_b and seg_b != buf_b)):
                        expanded_parts.append(buf)
                        buf = seg
                    else:
                        buf = f"{buf}，{seg}"
                if buf:
                    expanded_parts.append(buf)
            else:
                expanded_parts.append(part)

        # 合并前置纯背景片段到第一个有效提问子句，并过滤太短的碎片
        merged_clauses: list[str] = []
        pending_context = ""
        for part in expanded_parts:
            has_q = bool(_QUESTION_HINT_RE.search(part))
            has_b = bool(_matched_buckets(part))
            if not has_q and not merged_clauses:
                pending_context = f"{pending_context} {part}".strip() if pending_context else part
                continue
            if len(part) < 6 and merged_clauses:
                merged_clauses[-1] = f"{merged_clauses[-1]} {part}"
                continue
            if not has_q and not has_b and merged_clauses:
                merged_clauses[-1] = f"{merged_clauses[-1]}，{part}"
                continue
            if pending_context and not merged_clauses:
                # 仅在首个子句缺少必要主体时带入精简背景
                part = f"{pending_context}，{part}"
                pending_context = ""
            merged_clauses.append(part)

        # 去重并按需补齐共享锚点
        sub_queries: list[str] = []
        seen: set[str] = set()
        for clause in merged_clauses:
            enriched = _attach_anchors(clause, anchors)
            if len(enriched) < 6:
                continue
            if enriched not in seen:
                seen.add(enriched)
                sub_queries.append(enriched)

        if len(sub_queries) < 2:
            return [cleaned]

        limit = max(2, int(max_sub_queries))
        return sub_queries[:limit]


class OpenAICompatQueryDecomposer(QueryDecomposer):
    """可选轻量 LLM 多跳查询拆解器（兼容硅基流动 / DeepSeek / OpenAI，失败自动 Fail-Open 回退启发式）。"""

    mode = "llm"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_name: str,
        timeout: float = 10.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.timeout = timeout
        self._fallback = HeuristicQueryDecomposer()

    @property
    def is_enabled(self) -> bool:
        return True

    def decompose(self, query: str, *, max_sub_queries: int = 3) -> List[str]:
        cleaned = (query or "").strip()
        if not cleaned:
            return []
        # 先走低成本门控：单跳简单查询不花 LLM 调用
        heuristic = self._fallback.decompose(cleaned, max_sub_queries=max_sub_queries)
        if len(heuristic) <= 1 or not self.base_url or not self.model_name:
            return heuristic

        try:
            import httpx

            prompt = (
                "你是企业采购知识库检索规划器。请将下面包含多个独立问题的复合采购查询拆解为 "
                f"2 至 {max_sub_queries} 条互相独立的精简检索子查询，每条子查询必须保留关键限定词"
                "（如供应商等级、零件型号、年份、金额）。仅输出 JSON 对象：{\"sub_queries\": [...]}\n\n"
                f"原查询：{cleaned}"
            )
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            payload = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
            }
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            items = [str(s).strip() for s in parsed.get("sub_queries", []) if str(s).strip()]
            if len(items) >= 2:
                return items[:max_sub_queries]
        except Exception as exc:
            logger.warning("LLM query decomposition failed (%s); falling back to heuristic", exc)

        return heuristic


def build_query_decomposer(config: RAGConfig) -> QueryDecomposer:
    mode = (config.query_decompose_mode or "none").strip().lower()
    if mode in {"none", "off", "disabled", ""}:
        return NullQueryDecomposer()
    if mode == "heuristic":
        return HeuristicQueryDecomposer()
    if mode in {"llm", "openai_compat", "hybrid"}:
        api_base = config.query_decompose_api_base or config.embedding_api_base
        api_key = config.query_decompose_api_key or config.embedding_api_key
        return OpenAICompatQueryDecomposer(
            base_url=api_base,
            api_key=api_key,
            model_name=config.query_decompose_model,
            timeout=config.query_decompose_timeout,
        )
    logger.warning("Unknown RAG_QUERY_DECOMPOSE_MODE=%s; disabling decomposition", mode)
    return NullQueryDecomposer()
