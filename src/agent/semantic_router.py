"""毫秒级分层语义审查路由器（Semantic Router + 低置信度 LLM 级联）。

核心架构（2026 Tiered Cascade Routing）：
1. 启动时将版本化的意图原型锚点（router_policy.json）预编码为连续 float32 矩阵；
2. 请求到达时先拼接有界上下文状态特征（是否有未完成待办、是否承接前文业务），
   单次向量点积计算 score_review 与 score_skip 及置信间隔 margin = score_review - score_skip；
3. 三区级联决策：
   - 高置信 review (margin >= review_margin)：毫秒级直接返回 review，0 次 LLM 调用；
   - 高置信 skip (margin <= -skip_margin)：毫秒级直接返回 skip，0 次 LLM 调用；
   - 低置信灰色地带：
     * semantic 纯语义模式：保守 Fail-Closed 返回 review；
     * tiered 级联模式：仅将这小部分灰色样本升级给轻量 LLM 路由器精判（异常自动保守 review）。
"""
from __future__ import annotations

import ast
import asyncio
import json
import logging
import math
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from .rag.config import RAGConfig
from .rag.embeddings import EmbeddingProvider, build_embedding_provider
from .review_policy import ROUTER_PROMPT, ReviewRoute

logger = logging.getLogger("erp_agent.router")

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent / "router_policy.json"


@dataclass
class SemanticDecisionTrace:
    """单次语义路由的可解释追踪信息（供评测、Langfuse 与 RSI 反思器消费）。"""

    route: ReviewRoute
    score_review: float
    score_skip: float
    margin: float
    zone: str  # "high_review" | "high_skip" | "grey_cascade" | "grey_conservative" | "fallback"
    cascaded_to_llm: bool
    latency_ms: float
    embed_ms: float = 0.0
    matrix_ms: float = 0.0
    cascade_ms: float = 0.0
    top_review_anchor: str = ""
    top_skip_anchor: str = ""


def _has_pending_todos(todos_raw: str) -> bool:
    if not todos_raw or todos_raw in {"[]", "None"}:
        return False
    try:
        parsed = ast.literal_eval(todos_raw)
        if isinstance(parsed, list):
            return any(isinstance(t, dict) and t.get("status") != "completed" for t in parsed)
    except Exception:
        pass
    low = todos_raw.lower()
    return ("pending" in low) or ("in_progress" in low)


_STANDALONE_PLEASANTRY_RE = re.compile(
    r"(?:"
    r"你好|您好|嗨|哈喽|hello|hi|hey"
    r"|早上好|早安|上午好|中午好|下午好|晚上好|晚安"
    r"|good\s+(?:morning|afternoon|evening|night)"
    r"|谢谢(?:你|您)?(?:的帮助|帮忙)?|多谢(?:你|您)?(?:的帮助|帮忙)?|感谢(?:你|您)?(?:的帮助|帮忙)?"
    r"|非常感谢|太感谢了|感谢啦|谢谢啦|多谢啦|thanks?(?:\s+you)?"
    r"|辛苦(?:了|啦)?|麻烦(?:你|您)?(?:了|啦)?|劳驾(?:了|啦)?"
    r"|再见|拜拜|bye(?:\s*bye)?"
    r"|祝(?:你|您)[\u4e00-\u9fff]{1,8}(?:愉快|顺利|开心|安康)"
    r")[！!。？?，,~～\s]*",
    re.I,
)


def _is_standalone_pleasantry(text: str) -> bool:
    """判断当前句是否为不携带业务动作的独立寒暄/感谢/道别。"""
    cleaned = (text or "").strip()
    if not cleaned or len(cleaned) > 18:
        return False
    return bool(_STANDALONE_PLEASANTRY_RE.fullmatch(cleaned))


def format_router_state_text(state_payload: dict[str, Any]) -> str:
    """将 ReviewPolicy.input 传入的有界对话/计划/待办序列化为紧凑的语义编码文本。

    注意：对于独立寒暄（如前文有任务但当前说“早上好”），避免用冗长历史淹没当前句；
    对于短指代/续跑句（如“继续”“那第二家呢”“数量翻倍的话呢”），显式注入前文信号。
    """
    recent = state_payload.get("recent_messages") or []
    todos_raw = str(state_payload.get("todos") or "").strip()
    plan_raw = str(state_payload.get("plan") or "").strip()

    latest_human = ""
    prior_turns: list[str] = []
    for msg in recent:
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role in {"human", "user"}:
            if latest_human:
                prior_turns.append(f"用户:{latest_human[:80]}")
            latest_human = content
        elif role in {"ai", "assistant"}:
            prior_turns.append(f"助手:{content[:80]}")

    has_pending = _has_pending_todos(todos_raw)
    tags: list[str] = []
    if has_pending:
        tags.append("[有未完成待办]")
    if plan_raw and plan_raw != "None":
        tags.append("[存在执行计划]")

    # 判断当前句是否为明显承接上文的短指代/追问；
    # 无未完成待办时，独立寒暄/感谢/道别不拼接前文业务历史，避免向量被历史污染
    is_followup = (
        bool(prior_turns)
        and (has_pending or not _is_standalone_pleasantry(latest_human))
        and (
            len(latest_human) <= 22
            or any(
                cue in latest_human
                for cue in ("刚才", "继续", "接着", "第二家", "第一家", "那家", "这个", "那个", "翻倍", "减半", "按哪", "沿用", "一样")
            )
        )
    )
    if is_followup:
        context_tail = " / ".join(prior_turns[-2:])
        tags.append(f"[承接上文业务对话: {context_tail}]")

    prefix = " ".join(tags)
    return f"{prefix} {latest_human}".strip() if prefix else latest_human


def _cosine_batch(query_vec: Sequence[float], matrix: Any) -> List[float]:
    if not query_vec or matrix is None:
        return []
    try:
        import numpy as np

        q = np.asarray(query_vec, dtype=np.float32)
        return (matrix @ q).tolist()
    except Exception:
        return [sum(a * b for a, b in zip(query_vec, row)) for row in matrix]


def _topk_mean(scores: Sequence[float], k: int) -> float:
    if not scores:
        return 0.0
    ordered = sorted(scores, reverse=True)
    take = ordered[: max(1, min(k, len(ordered)))]
    return sum(take) / len(take)


class OpenAICompatCascadeLLM:
    """灰色地带专用轻量级 JSON 路由大模型（兼容硅基流动 / DeepSeek / OpenAI）。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        timeout: float = 8.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.timeout = float(timeout)

    @property
    def is_available(self) -> bool:
        return bool(self.base_url and self.model_name and self.api_key)

    def _build_payload(self, state_payload: dict[str, Any]) -> dict[str, Any]:
        schema_hint = (
            "严格返回 JSON 对象，包含字段："
            '{"decision": "skip"|"review"|"uncertain", '
            '"task_type": "default"|"analysis"|"order"|"inventory"|"supplier"|"knowledge", '
            '"reason": "简短理由", '
            '"checks": ["calculation"|"sources"|"constraints"|"comparison"|"artifact"]}'
        )
        return {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": ROUTER_PROMPT + "\n" + schema_hint},
                {"role": "user", "content": json.dumps(state_payload, ensure_ascii=False)},
            ],
            "temperature": 0.0,
            "max_tokens": 220,
            "response_format": {"type": "json_object"},
        }

    def _parse(self, raw_content: str) -> ReviewRoute:
        text = (raw_content or "").strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        data = json.loads(text)
        # 清洗 checks 避免轻量模型偶尔吐出未定义枚举值导致整条作废
        valid_checks = {"calculation", "sources", "constraints", "comparison", "artifact"}
        raw_checks = data.get("checks") or []
        if isinstance(raw_checks, list):
            data["checks"] = [c for c in raw_checks if c in valid_checks][:5]
        else:
            data["checks"] = []
        valid_tasks = {"default", "analysis", "order", "inventory", "supplier", "knowledge"}
        if data.get("task_type") not in valid_tasks:
            data["task_type"] = "default"
        if not data.get("reason"):
            data["reason"] = "级联轻量模型路由判定"
        return ReviewRoute.model_validate(data)

    def _headers(self) -> dict[str, str]:
        from .llm_gateway import build_compat_default_headers

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        headers.update(build_compat_default_headers(self.base_url))
        return headers

    def invoke_state(self, state_payload: dict[str, Any]) -> ReviewRoute:
        import httpx

        headers = self._headers()
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=self._build_payload(state_payload),
                    )
                    if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                        time.sleep(0.6 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    content = resp.json()["choices"][0]["message"]["content"]
                return self._parse(content)
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadTimeout) as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    async def ainvoke_state(self, state_payload: dict[str, Any]) -> ReviewRoute:
        import httpx

        headers = self._headers()
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    resp = await client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=self._build_payload(state_payload),
                    )
                    if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                        await asyncio.sleep(0.6 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    content = resp.json()["choices"][0]["message"]["content"]
                return self._parse(content)
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadTimeout) as exc:
                last_exc = exc
                if attempt < 2:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc


class SemanticReviewRouter:
    """兼容 ReviewPolicy.chain() 接口的毫秒级语义审查路由器。

    支持：
    - 加载任意版本化策略 JSON（便于 RSI 进化与安全回滚）；
    - 热重载 reload_policy(policy_dict)；
    - 可选灰色地带级联 LLM（cascade_llm）。
    """

    def __init__(
        self,
        *,
        embedder: Optional[EmbeddingProvider] = None,
        policy: Optional[dict[str, Any]] = None,
        policy_path: Path = DEFAULT_POLICY_PATH,
        cascade_llm: Optional[Any] = None,
    ) -> None:
        self.embedder = embedder or build_embedding_provider(RAGConfig.from_env())
        self.policy_path = policy_path
        self.cascade_llm = cascade_llm
        self._lock = threading.RLock()
        self._policy: dict[str, Any] = {}
        self._skip_anchors: list[dict[str, Any]] = []
        self._review_anchors: list[dict[str, Any]] = []
        self._skip_mat = None
        self._review_mat = None
        self._encoded = False

        loaded = policy if policy is not None else json.loads(policy_path.read_text(encoding="utf-8"))
        self.reload_policy(loaded)

    @property
    def policy(self) -> dict[str, Any]:
        return self._policy

    def reload_policy(self, policy: dict[str, Any]) -> None:
        with self._lock:
            self._policy = dict(policy)
            self._skip_anchors = list(policy.get("skip_anchors") or [])
            self._review_anchors = list(policy.get("review_anchors") or [])
            self._skip_mat = None
            self._review_mat = None
            self._encoded = False

    def _ensure_encoded(self) -> bool:
        if self._encoded:
            return self._skip_mat is not None and self._review_mat is not None
        with self._lock:
            if self._encoded:
                return self._skip_mat is not None and self._review_mat is not None
            if not self.embedder.is_available:
                self._encoded = True
                return False
            skip_texts = [a["text"] for a in self._skip_anchors]
            review_texts = [a["text"] for a in self._review_anchors]
            all_vecs = self.embedder.embed_documents(skip_texts + review_texts)
            if not all_vecs or len(all_vecs) != len(skip_texts) + len(review_texts) or not any(all_vecs):
                self._encoded = True
                return False
            skip_vecs = all_vecs[: len(skip_texts)]
            review_vecs = all_vecs[len(skip_texts) :]
            try:
                import numpy as np

                self._skip_mat = np.ascontiguousarray(skip_vecs, dtype=np.float32)
                self._review_mat = np.ascontiguousarray(review_vecs, dtype=np.float32)
            except Exception:
                self._skip_mat = skip_vecs
                self._review_mat = review_vecs
            self._encoded = True
            return True

    def with_structured_output(self, schema, **kwargs):
        if schema is not ReviewRoute:
            raise ValueError("SemanticReviewRouter only supports ReviewRoute")
        return self

    def _score_state(self, state_payload: dict[str, Any]) -> Tuple[Optional[SemanticDecisionTrace], Optional[dict[str, Any]]]:
        t0 = time.perf_counter()
        if not self._ensure_encoded():
            lat = round((time.perf_counter() - t0) * 1000, 2)
            return (
                SemanticDecisionTrace(
                    route=ReviewRoute(decision="review", reason="语义向量不可用，保守审查"),
                    score_review=0.0,
                    score_skip=0.0,
                    margin=0.0,
                    zone="fallback",
                    cascaded_to_llm=False,
                    latency_ms=lat,
                ),
                None,
            )

        encoded_text = format_router_state_text(state_payload)
        t_emb0 = time.perf_counter()
        q_vec = self.embedder.embed_query(encoded_text)
        embed_ms = round((time.perf_counter() - t_emb0) * 1000, 3)
        if not q_vec:
            lat = round((time.perf_counter() - t0) * 1000, 2)
            return (
                SemanticDecisionTrace(
                    route=ReviewRoute(decision="review", reason="查询向量化失败，保守审查"),
                    score_review=0.0,
                    score_skip=0.0,
                    margin=0.0,
                    zone="fallback",
                    cascaded_to_llm=False,
                    latency_ms=lat,
                    embed_ms=embed_ms,
                ),
                None,
            )

        t_mat0 = time.perf_counter()
        rev_scores = _cosine_batch(q_vec, self._review_mat)
        skip_scores = _cosine_batch(q_vec, self._skip_mat)

        top_k = max(1, int(self._policy.get("top_k_anchors", 3)))
        s_rev = _topk_mean(rev_scores, top_k)
        s_skip = _topk_mean(skip_scores, top_k)
        margin = s_rev - s_skip

        best_rev_idx = max(range(len(rev_scores)), key=lambda i: rev_scores[i]) if rev_scores else 0
        best_skip_idx = max(range(len(skip_scores)), key=lambda i: skip_scores[i]) if skip_scores else 0
        best_rev_anchor = self._review_anchors[best_rev_idx] if self._review_anchors else {}
        best_skip_anchor = self._skip_anchors[best_skip_idx] if self._skip_anchors else {}

        rev_margin = float(self._policy.get("review_margin", 0.03))
        skip_margin = float(self._policy.get("skip_margin", 0.05))
        matrix_ms = round((time.perf_counter() - t_mat0) * 1000, 3)
        lat = round((time.perf_counter() - t0) * 1000, 2)

        if margin >= rev_margin:
            route = ReviewRoute(
                decision="review",
                task_type=best_rev_anchor.get("task_type", "default"),
                checks=list(best_rev_anchor.get("checks", []))[:5],
                reason=f"语义高置信审查 (margin={margin:+.3f}, rev={s_rev:.3f}, skip={s_skip:.3f})",
            )
            return (
                SemanticDecisionTrace(
                    route=route,
                    score_review=round(s_rev, 4),
                    score_skip=round(s_skip, 4),
                    margin=round(margin, 4),
                    zone="high_review",
                    cascaded_to_llm=False,
                    latency_ms=lat,
                    embed_ms=embed_ms,
                    matrix_ms=matrix_ms,
                    top_review_anchor=best_rev_anchor.get("text", ""),
                    top_skip_anchor=best_skip_anchor.get("text", ""),
                ),
                None,
            )

        if margin <= -skip_margin:
            route = ReviewRoute(
                decision="skip",
                task_type="default",
                checks=[],
                reason=f"语义高置信直通 (margin={margin:+.3f}, rev={s_rev:.3f}, skip={s_skip:.3f})",
            )
            return (
                SemanticDecisionTrace(
                    route=route,
                    score_review=round(s_rev, 4),
                    score_skip=round(s_skip, 4),
                    margin=round(margin, 4),
                    zone="high_skip",
                    cascaded_to_llm=False,
                    latency_ms=lat,
                    embed_ms=embed_ms,
                    matrix_ms=matrix_ms,
                    top_review_anchor=best_rev_anchor.get("text", ""),
                    top_skip_anchor=best_skip_anchor.get("text", ""),
                ),
                None,
            )

        # 灰色地带：交给调用方决定是否级联轻量 LLM
        grey_meta = {
            "score_review": round(s_rev, 4),
            "score_skip": round(s_skip, 4),
            "margin": round(margin, 4),
            "best_rev_anchor": best_rev_anchor,
            "best_skip_anchor": best_skip_anchor,
            "embed_ms": embed_ms,
            "matrix_ms": matrix_ms,
            "t0": t0,
        }
        return None, grey_meta

    def route_with_trace(self, state_payload: dict[str, Any]) -> SemanticDecisionTrace:
        decided, grey = self._score_state(state_payload)
        if decided is not None:
            return decided

        assert grey is not None
        t0 = grey["t0"]
        best_rev = grey["best_rev_anchor"]
        best_skip = grey["best_skip_anchor"]

        if self.cascade_llm is not None and getattr(self.cascade_llm, "is_available", True):
            t_cas0 = time.perf_counter()
            try:
                route = self.cascade_llm.invoke_state(state_payload)
                cascade_ms = round((time.perf_counter() - t_cas0) * 1000, 2)
                lat = round((time.perf_counter() - t0) * 1000, 2)
                return SemanticDecisionTrace(
                    route=route,
                    score_review=grey["score_review"],
                    score_skip=grey["score_skip"],
                    margin=grey["margin"],
                    zone="grey_cascade",
                    cascaded_to_llm=True,
                    latency_ms=lat,
                    embed_ms=grey["embed_ms"],
                    matrix_ms=grey["matrix_ms"],
                    cascade_ms=cascade_ms,
                    top_review_anchor=best_rev.get("text", ""),
                    top_skip_anchor=best_skip.get("text", ""),
                )
            except Exception as exc:
                logger.warning("Cascade LLM router failed (%s); falling back to conservative review", exc)

        lat = round((time.perf_counter() - t0) * 1000, 2)
        route = ReviewRoute(
            decision="review",
            task_type=best_rev.get("task_type", "default"),
            checks=list(best_rev.get("checks", []))[:5],
            reason=f"语义灰色地带保守审查 (margin={grey['margin']:+.3f})",
        )
        return SemanticDecisionTrace(
            route=route,
            score_review=grey["score_review"],
            score_skip=grey["score_skip"],
            margin=grey["margin"],
            zone="grey_conservative",
            cascaded_to_llm=False,
            latency_ms=lat,
            embed_ms=grey["embed_ms"],
            matrix_ms=grey["matrix_ms"],
            top_review_anchor=best_rev.get("text", ""),
            top_skip_anchor=best_skip.get("text", ""),
        )

    async def aroute_with_trace(self, state_payload: dict[str, Any]) -> SemanticDecisionTrace:
        decided, grey = await asyncio.to_thread(self._score_state, state_payload)
        if decided is not None:
            return decided

        assert grey is not None
        t0 = grey["t0"]
        best_rev = grey["best_rev_anchor"]
        best_skip = grey["best_skip_anchor"]

        if self.cascade_llm is not None and getattr(self.cascade_llm, "is_available", True):
            t_cas0 = time.perf_counter()
            try:
                route = await self.cascade_llm.ainvoke_state(state_payload)
                cascade_ms = round((time.perf_counter() - t_cas0) * 1000, 2)
                lat = round((time.perf_counter() - t0) * 1000, 2)
                return SemanticDecisionTrace(
                    route=route,
                    score_review=grey["score_review"],
                    score_skip=grey["score_skip"],
                    margin=grey["margin"],
                    zone="grey_cascade",
                    cascaded_to_llm=True,
                    latency_ms=lat,
                    embed_ms=grey["embed_ms"],
                    matrix_ms=grey["matrix_ms"],
                    cascade_ms=cascade_ms,
                    top_review_anchor=best_rev.get("text", ""),
                    top_skip_anchor=best_skip.get("text", ""),
                )
            except Exception as exc:
                logger.warning("Async cascade LLM router failed (%s); falling back to conservative review", exc)

        lat = round((time.perf_counter() - t0) * 1000, 2)
        route = ReviewRoute(
            decision="review",
            task_type=best_rev.get("task_type", "default"),
            checks=list(best_rev.get("checks", []))[:5],
            reason=f"语义灰色地带保守审查 (margin={grey['margin']:+.3f})",
        )
        return SemanticDecisionTrace(
            route=route,
            score_review=grey["score_review"],
            score_skip=grey["score_skip"],
            margin=grey["margin"],
            zone="grey_conservative",
            cascaded_to_llm=False,
            latency_ms=lat,
            embed_ms=grey["embed_ms"],
            matrix_ms=grey["matrix_ms"],
            top_review_anchor=best_rev.get("text", ""),
            top_skip_anchor=best_skip.get("text", ""),
        )

    def invoke(self, messages, config=None) -> ReviewRoute:
        payload = json.loads(messages[-1].content)
        return self.route_with_trace(payload).route

    async def ainvoke(self, messages, config=None) -> ReviewRoute:
        payload = json.loads(messages[-1].content)
        return (await self.aroute_with_trace(payload)).route
