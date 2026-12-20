"""可插拔 Cross-Encoder 精排提供器：支持在线 Rerank API（硅基流动/Jina/vLLM）、本地 ONNX 与降级关闭。

设计原则：
- Fail-Open：精排服务网络异常或不可用时返回 None，由 HybridRetriever 优雅降级回 Stage-1 RRF 排序，不中断检索主流程；
- 置信度可校准：输出原始相关性分值（通常 0~1），支持基于 dev 集校准的拒答门槛过滤库外噪声。
"""
from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from .config import RAGConfig

logger = logging.getLogger("erp_agent.rag")


class RerankerProvider(ABC):
    """两阶段检索精排统一接口。"""

    mode: str = "none"
    model_name: str = ""

    @property
    def is_available(self) -> bool:
        return False

    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: Optional[int] = None,
    ) -> Optional[List[Tuple[int, float]]]:
        """对候选文档重排，返回按分数降序排列的 [(doc_index, relevance_score), ...]。

        返回 None 表示精排调用失败，调用方应 Fail-Open 降级回粗排结果。
        """


class NullRerankerProvider(RerankerProvider):
    """未启用精排时的空实现。"""

    mode = "none"
    model_name = "none"

    @property
    def is_available(self) -> bool:
        return False

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: Optional[int] = None,
    ) -> Optional[List[Tuple[int, float]]]:
        return None


class OpenAICompatRerankerProvider(RerankerProvider):
    """标准 /rerank HTTP API 提供器（兼容硅基流动 SiliconFlow / Jina AI / vLLM / Xinference）。"""

    mode = "openai_compat"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        timeout: float = 30.0,
        max_retries: int = 2,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))

    @property
    def is_available(self) -> bool:
        return bool(self.base_url and self.model_name)

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: Optional[int] = None,
    ) -> Optional[List[Tuple[int, float]]]:
        if not query or not documents or not self.is_available:
            return []

        import httpx

        url = f"{self.base_url}/rerank"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        limit = len(documents) if top_n is None else max(1, min(int(top_n), len(documents)))
        payload = {
            "model": self.model_name,
            "query": query,
            "documents": list(documents),
            "top_n": limit,
            "return_documents": False,
        }

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                    body = resp.json()

                raw_results = body.get("results") or body.get("data") or []
                parsed: list[tuple[int, float]] = []
                for item in raw_results:
                    idx = item.get("index")
                    score = item.get("relevance_score")
                    if score is None:
                        score = item.get("score")
                    if idx is None or score is None:
                        continue
                    idx_int = int(idx)
                    if 0 <= idx_int < len(documents):
                        parsed.append((idx_int, float(score)))
                parsed.sort(key=lambda pair: pair[1], reverse=True)
                return parsed[:limit]
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))

        logger.warning(
            "Reranker API '%s' failed after %d attempt(s) (%s); falling back to RRF",
            self.model_name,
            self.max_retries + 1,
            last_exc,
        )
        return None


class FastEmbedRerankerProvider(RerankerProvider):
    """本地 ONNX Cross-Encoder 精排提供器（依赖 fastembed TextCrossEncoder，懒加载）。"""

    mode = "local"

    def __init__(
        self,
        model_name: str = "jinaai/jina-reranker-v2-base-multilingual",
        cache_dir: Optional[str] = None,
    ):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model = None
        self._load_failed = False
        self._lock = threading.Lock()

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        if self._load_failed:
            return None
        with self._lock:
            if self._model is not None:
                return self._model
            if self._load_failed:
                return None
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                kwargs = {"model_name": self.model_name}
                if self.cache_dir:
                    Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
                    kwargs["cache_dir"] = self.cache_dir
                logger.info("Loading local FastEmbed reranker: %s", self.model_name)
                self._model = TextCrossEncoder(**kwargs)
                return self._model
            except Exception as exc:
                self._load_failed = True
                logger.warning(
                    "Local FastEmbed reranker '%s' unavailable (%s); falling back to RRF",
                    self.model_name,
                    exc,
                )
                return None

    @property
    def is_available(self) -> bool:
        return not self._load_failed

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: Optional[int] = None,
    ) -> Optional[List[Tuple[int, float]]]:
        if not query or not documents:
            return []
        model = self._ensure_model()
        if model is None:
            return None
        try:
            scores = list(model.rerank(query, list(documents)))
            paired = [(idx, float(sc)) for idx, sc in enumerate(scores)]
            paired.sort(key=lambda pair: pair[1], reverse=True)
            limit = len(documents) if top_n is None else max(1, min(int(top_n), len(documents)))
            return paired[:limit]
        except Exception as exc:
            logger.warning("Local rerank failed (%s); falling back to RRF", exc)
            return None


def build_reranker_provider(config: RAGConfig) -> RerankerProvider:
    """按配置构造 RerankerProvider，未配置或关闭时返回 NullRerankerProvider。"""
    provider = (config.rerank_provider or "none").strip().lower()
    if provider in {"none", "off", "disabled", ""}:
        return NullRerankerProvider()

    if provider in {"openai", "openai_compat", "api", "siliconflow", "jina"}:
        api_base = config.rerank_api_base or config.embedding_api_base
        api_key = config.rerank_api_key or config.embedding_api_key
        if not api_base:
            logger.warning(
                "RAG_RERANK_PROVIDER=%s but no API base configured; disabling reranker",
                provider,
            )
            return NullRerankerProvider()
        return OpenAICompatRerankerProvider(
            base_url=api_base,
            api_key=api_key,
            model_name=config.rerank_model,
            timeout=config.rerank_timeout,
        )

    if provider == "local":
        return FastEmbedRerankerProvider(
            model_name=config.rerank_model,
            cache_dir=config.embedding_cache_dir or None,
        )

    logger.warning("Unknown RAG_RERANK_PROVIDER=%s; disabling reranker", provider)
    return NullRerankerProvider()
