"""多供应商熔断 LLM 网关（Multi-Provider Circuit-Breaker LLM Gateway）。

解决原项目 config.py 硬编码单一 ChatDeepSeek 供应商带来的三大生产风险：
1. 单点故障：主厂商超时/限流/5xx 时，自动无感故障转移至备用供应商；
2. 级联雪崩：三态熔断器（Closed / Open / Half-Open）快速跳过已宕机节点，零等待保护延迟；
3. 成本分层：支持 reasoning（思考/重任务）与 fast（评审/轻量）双层路由，统一兼容 LangChain 调用链。
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, List, Literal, Optional, Sequence, Tuple

from .env_utils import get_env

logger = logging.getLogger("erp_agent.llm_gateway")


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class ProviderEndpoint:
    """单个 LLM 供应商端点配置（禁止将 api_key 写入日志或健康报表）。"""

    name: str
    provider: Literal["deepseek", "openai_compat", "anthropic"]
    model: str
    base_url: str = ""
    api_key: str = ""
    tier: Literal["reasoning", "fast", "any"] = "any"
    priority: int = 10
    timeout: Optional[float] = None
    max_retries: int = 0
    thinking: bool = False
    temperature: float = 0.1
    max_tokens: int = 4096
    extra_kwargs: Dict[str, Any] = field(default_factory=dict)


class ProviderCircuitBreaker:
    """线程安全的三态熔断器：Closed → Open → Half-Open → Closed/Open。"""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 30.0,
        half_open_max_probes: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout_seconds <= 0:
            raise ValueError("recovery_timeout_seconds must be > 0")
        if half_open_max_probes < 1:
            raise ValueError("half_open_max_probes must be >= 1")
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = float(recovery_timeout_seconds)
        self.half_open_max_probes = half_open_max_probes
        self._clock = clock
        self._lock = threading.RLock()
        self._state: CircuitState = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._opened_at: Optional[float] = None
        self._half_open_in_flight = 0
        self._trip_count = 0
        self._last_error_type = ""

    def state(self) -> CircuitState:
        with self._lock:
            return self._state

    def allow_request(self) -> bool:
        with self._lock:
            if self._state == CircuitState.CLOSED:
                return True
            if self._state == CircuitState.OPEN:
                assert self._opened_at is not None
                if (self._clock() - self._opened_at) >= self.recovery_timeout_seconds:
                    self._state = CircuitState.HALF_OPEN
                    self._half_open_in_flight = 1
                    return True
                return False
            # HALF_OPEN：只允许受限数量的探测请求放行
            if self._half_open_in_flight < self.half_open_max_probes:
                self._half_open_in_flight += 1
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self._success_count += 1
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.CLOSED
                self._half_open_in_flight = 0
                self._failure_count = 0
                self._opened_at = None
                self._last_error_type = ""
            elif self._state == CircuitState.CLOSED:
                self._failure_count = 0

    def record_failure(self, error_type: str = "") -> None:
        with self._lock:
            self._last_error_type = error_type
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._half_open_in_flight = 0
                self._trip_count += 1
                return
            self._failure_count += 1
            if self._state == CircuitState.CLOSED and self._failure_count >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._trip_count += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self._state.value,
                "failure_count": self._failure_count,
                "success_count": self._success_count,
                "trip_count": self._trip_count,
                "last_error_type": self._last_error_type,
                "half_open_in_flight": self._half_open_in_flight,
            }


class AllProvidersUnavailableError(RuntimeError):
    """所有候选供应商端点均失败或处于熔断跳过状态。"""

    def __init__(self, attempts: List[Dict[str, Any]]) -> None:
        self.attempts = list(attempts)
        summary = ", ".join(
            f"{a['endpoint']}:{a['status']}({a.get('error_type') or '-'})"
            for a in self.attempts
        )
        super().__init__(f"All LLM providers unavailable: [{summary}]")


def build_compat_default_headers(base_url: str) -> Dict[str, str]:
    """为需要额外会话头的 OpenAI 兼容网关（如 OpenCode Go）注入默认请求头。"""
    normalized = (base_url or "").strip().lower()
    if "opencode.ai" in normalized:
        session_id = get_env("OPENCODE_SESSION_ID", "erp-agent-default").strip() or "erp-agent-default"
        return {"x-opencode-session": session_id}
    return {}


def build_langchain_model(endpoint: ProviderEndpoint) -> Any:
    """按 provider 类型惰性构造对应 LangChain ChatModel（不打印任何密钥）。"""
    common: Dict[str, Any] = {
        "model": endpoint.model,
        "api_key": endpoint.api_key,
        "max_tokens": endpoint.max_tokens,
        "max_retries": endpoint.max_retries,
    }
    if endpoint.base_url:
        common["base_url"] = endpoint.base_url
    if endpoint.timeout is not None:
        common["timeout"] = endpoint.timeout
    common.update(endpoint.extra_kwargs)

    if endpoint.provider == "deepseek":
        from langchain_deepseek import ChatDeepSeek

        if endpoint.thinking:
            return ChatDeepSeek(
                **common,
                extra_body={"thinking": {"type": "enabled"}},
            )
        return ChatDeepSeek(
            **common,
            temperature=endpoint.temperature,
            extra_body={"thinking": {"type": "disabled"}},
        )

    if endpoint.provider == "openai_compat":
        from langchain_openai import ChatOpenAI

        extra_headers = build_compat_default_headers(endpoint.base_url)
        if extra_headers:
            merged_headers = dict(common.get("default_headers") or {})
            for hk, hv in extra_headers.items():
                merged_headers.setdefault(hk, hv)
            common["default_headers"] = merged_headers
        return ChatOpenAI(
            **common,
            temperature=endpoint.temperature,
        )

    if endpoint.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            **common,
            temperature=endpoint.temperature,
        )

    raise ValueError(f"Unsupported provider: {endpoint.provider}")


def _replay_transforms(model: Any, transforms: Sequence[Tuple[str, tuple, dict]]) -> Any:
    runnable = model
    for method_name, args, kwargs in transforms:
        method = getattr(runnable, method_name)
        runnable = method(*args, **kwargs)
    return runnable


class GatewayModelClient:
    """兼容 LangChain 调用习惯的网关代理对象（支持 bind / bind_tools / with_structured_output 跨故障转移重放）。"""

    def __init__(
        self,
        gateway: "MultiProviderLLMGateway",
        tier: str,
        transforms: Tuple[Tuple[str, tuple, dict], ...] = (),
    ) -> None:
        self._gateway = gateway
        self.tier = tier
        self._transforms = transforms

    def _clone_with(self, method_name: str, *args: Any, **kwargs: Any) -> "GatewayModelClient":
        return GatewayModelClient(
            gateway=self._gateway,
            tier=self.tier,
            transforms=(*self._transforms, (method_name, args, kwargs)),
        )

    def bind(self, **kwargs: Any) -> "GatewayModelClient":
        return self._clone_with("bind", **kwargs)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "GatewayModelClient":
        return self._clone_with("bind_tools", tools, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "GatewayModelClient":
        return self._clone_with("with_structured_output", schema, **kwargs)

    def invoke(self, input: Any, config: Optional[Any] = None, **kwargs: Any) -> Any:
        candidates = self._gateway.endpoints_for_tier(self.tier)
        attempts: List[Dict[str, Any]] = []
        for idx, ep in enumerate(candidates):
            breaker = self._gateway._breakers[ep.name]
            if not breaker.allow_request():
                attempts.append({"endpoint": ep.name, "status": "skipped_open_circuit", "error_type": "CircuitOpen"})
                self._gateway._record_skip()
                continue
            t0 = time.perf_counter()
            try:
                base_model = self._gateway._get_or_build_model(ep)
                runnable = _replay_transforms(base_model, self._transforms)
                call_kwargs = dict(kwargs)
                if config is not None:
                    call_kwargs["config"] = config
                result = runnable.invoke(input, **call_kwargs)
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                breaker.record_success()
                self._gateway._record_call(
                    endpoint=ep.name,
                    tier=self.tier,
                    latency_ms=latency_ms,
                    fallback_used=(idx > 0),
                    status="ok",
                )
                return result
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                err_type = type(exc).__name__
                breaker.record_failure(err_type)
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                self._gateway._record_call(
                    endpoint=ep.name,
                    tier=self.tier,
                    latency_ms=latency_ms,
                    fallback_used=(idx > 0),
                    status=f"error:{err_type}",
                )
                attempts.append({"endpoint": ep.name, "status": "failed", "error_type": err_type})
                logger.warning("LLM gateway endpoint %s failed (%s); failing over", ep.name, err_type)
        raise AllProvidersUnavailableError(attempts)

    async def ainvoke(self, input: Any, config: Optional[Any] = None, **kwargs: Any) -> Any:
        candidates = self._gateway.endpoints_for_tier(self.tier)
        attempts: List[Dict[str, Any]] = []
        for idx, ep in enumerate(candidates):
            breaker = self._gateway._breakers[ep.name]
            if not breaker.allow_request():
                attempts.append({"endpoint": ep.name, "status": "skipped_open_circuit", "error_type": "CircuitOpen"})
                self._gateway._record_skip()
                continue
            t0 = time.perf_counter()
            try:
                base_model = self._gateway._get_or_build_model(ep)
                runnable = _replay_transforms(base_model, self._transforms)
                call_kwargs = dict(kwargs)
                if config is not None:
                    call_kwargs["config"] = config
                result = await runnable.ainvoke(input, **call_kwargs)
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                breaker.record_success()
                self._gateway._record_call(
                    endpoint=ep.name,
                    tier=self.tier,
                    latency_ms=latency_ms,
                    fallback_used=(idx > 0),
                    status="ok",
                )
                return result
            except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
                raise
            except Exception as exc:
                err_type = type(exc).__name__
                breaker.record_failure(err_type)
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                self._gateway._record_call(
                    endpoint=ep.name,
                    tier=self.tier,
                    latency_ms=latency_ms,
                    fallback_used=(idx > 0),
                    status=f"error:{err_type}",
                )
                attempts.append({"endpoint": ep.name, "status": "failed", "error_type": err_type})
                logger.warning("Async LLM gateway endpoint %s failed (%s); failing over", ep.name, err_type)
        raise AllProvidersUnavailableError(attempts)


class MultiProviderLLMGateway:
    """多供应商高可用 LLM 网关（分层路由 + 三态熔断 + 自动故障转移 + 脱敏健康报表）。"""

    def __init__(
        self,
        endpoints: Sequence[ProviderEndpoint],
        *,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 30.0,
        half_open_max_probes: int = 1,
        clock: Callable[[], float] = time.monotonic,
        model_factory: Callable[[ProviderEndpoint], Any] = build_langchain_model,
        max_recent_calls: int = 50,
    ) -> None:
        if not endpoints:
            raise ValueError("MultiProviderLLMGateway requires at least one ProviderEndpoint")
        self._endpoints: List[ProviderEndpoint] = list(endpoints)
        self._model_factory = model_factory
        self._lock = threading.RLock()
        self._models: Dict[str, Any] = {}
        self._breakers: Dict[str, ProviderCircuitBreaker] = {
            ep.name: ProviderCircuitBreaker(
                failure_threshold=failure_threshold,
                recovery_timeout_seconds=recovery_timeout_seconds,
                half_open_max_probes=half_open_max_probes,
                clock=clock,
            )
            for ep in self._endpoints
        }
        self._total_calls = 0
        self._fallback_calls = 0
        self._open_circuit_skips = 0
        self._recent_calls: Deque[Dict[str, Any]] = deque(maxlen=max_recent_calls)

    def _get_or_build_model(self, endpoint: ProviderEndpoint) -> Any:
        with self._lock:
            if endpoint.name not in self._models:
                self._models[endpoint.name] = self._model_factory(endpoint)
            return self._models[endpoint.name]

    def _record_skip(self) -> None:
        with self._lock:
            self._open_circuit_skips += 1

    def _record_call(
        self,
        *,
        endpoint: str,
        tier: str,
        latency_ms: float,
        fallback_used: bool,
        status: str,
    ) -> None:
        with self._lock:
            self._total_calls += 1
            if fallback_used and status == "ok":
                self._fallback_calls += 1
            self._recent_calls.append(
                {
                    "endpoint": endpoint,
                    "tier": tier,
                    "latency_ms": latency_ms,
                    "fallback_used": fallback_used,
                    "status": status,
                }
            )

    def endpoints_for_tier(self, tier: str) -> List[ProviderEndpoint]:
        """优先选择匹配 tier 或 any 的端点（按优先级升序），再把其余端点作兜底备选。"""
        preferred = [ep for ep in self._endpoints if ep.tier in (tier, "any")]
        secondary = [ep for ep in self._endpoints if ep.tier not in (tier, "any")]
        preferred.sort(key=lambda ep: (0 if ep.tier == tier else 1, ep.priority, ep.name))
        secondary.sort(key=lambda ep: (ep.priority, ep.name))
        return preferred + secondary

    def get_model(self, tier: Literal["reasoning", "fast"] = "reasoning") -> GatewayModelClient:
        return GatewayModelClient(gateway=self, tier=tier)

    def health_report(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "endpoints": {
                    ep.name: {
                        "provider": ep.provider,
                        "model": ep.model,
                        "tier": ep.tier,
                        "priority": ep.priority,
                        "circuit": self._breakers[ep.name].snapshot(),
                    }
                    for ep in self._endpoints
                },
                "stats": {
                    "total_calls": self._total_calls,
                    "fallback_calls": self._fallback_calls,
                    "open_circuit_skips": self._open_circuit_skips,
                    "recent_calls": list(self._recent_calls),
                },
            }

    @classmethod
    def from_env(cls) -> "MultiProviderLLMGateway":
        """从环境变量组装主备多供应商端点（自动复用现有 DeepSeek 与兼容端点配置）。"""
        endpoints: List[ProviderEndpoint] = []

        ds_key = get_env("DEEPSEEK_API_KEY", "")
        ds_model = get_env("LLM_MODEL", "deepseek-flash")
        ds_base = get_env("LLM_BASE_URL", "https://api.deepseek.com")
        ds_effort = get_env("LLM_REASONING_EFFORT", "high")
        if ds_key:
            endpoints.append(
                ProviderEndpoint(
                    name="deepseek-reasoning",
                    provider="deepseek",
                    model=ds_model,
                    base_url=ds_base,
                    api_key=ds_key,
                    tier="reasoning",
                    priority=10,
                    thinking=True,
                    max_retries=0,
                    extra_kwargs={"reasoning_effort": ds_effort},
                )
            )
            endpoints.append(
                ProviderEndpoint(
                    name="deepseek-fast",
                    provider="deepseek",
                    model=ds_model,
                    base_url=ds_base,
                    api_key=ds_key,
                    tier="fast",
                    priority=10,
                    thinking=False,
                    max_retries=0,
                )
            )

        default_compat_base = get_env("RAG_EMBEDDING_API_BASE", get_env("EMBEDDING_API_BASE", ""))
        default_compat_key = get_env("RAG_EMBEDDING_API_KEY", get_env("EMBEDDING_API_KEY", ""))

        primary_provider = get_env("LLM_PROVIDER", "deepseek").strip().lower()
        if primary_provider == "openai_compat" and not ds_key:
            compat_model = get_env("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
            compat_base = get_env("LLM_BASE_URL", default_compat_base)
            compat_key = get_env("LLM_API_KEY", get_env("OPENAI_API_KEY", default_compat_key))
            if compat_model and compat_base and compat_key:
                endpoints.append(
                    ProviderEndpoint(
                        name="openai-compat-primary",
                        provider="openai_compat",
                        model=compat_model,
                        base_url=compat_base,
                        api_key=compat_key,
                        tier="any",
                        priority=10,
                        max_retries=0,
                    )
                )

        fast_model = get_env("LLM_FAST_MODEL", "")
        fast_base = get_env("LLM_FAST_BASE_URL", default_compat_base)
        fast_key = get_env("LLM_FAST_API_KEY", default_compat_key)
        if fast_model and fast_base and fast_key:
            endpoints.append(
                ProviderEndpoint(
                    name="fast-openai-compat",
                    provider="openai_compat",
                    model=fast_model,
                    base_url=fast_base,
                    api_key=fast_key,
                    tier="fast",
                    priority=20,
                    max_retries=0,
                )
            )

        fb_model = get_env("LLM_FALLBACK_MODEL", "")
        fb_base = get_env(
            "LLM_FALLBACK_BASE_URL",
            get_env("LLM_FALLBACK_API_BASE", default_compat_base),
        )
        fb_key = get_env("LLM_FALLBACK_API_KEY", default_compat_key)
        if fb_model and fb_base and fb_key:
            endpoints.append(
                ProviderEndpoint(
                    name="fallback-openai-compat",
                    provider="openai_compat",
                    model=fb_model,
                    base_url=fb_base,
                    api_key=fb_key,
                    tier="any",
                    priority=30,
                    max_retries=0,
                )
            )

        if not endpoints:
            # 保持与原 config.py 兼容：即使密钥为空也构造默认主端点，调用时由网关/SDK 抛出明确异常
            endpoints.append(
                ProviderEndpoint(
                    name="deepseek-default",
                    provider="deepseek",
                    model=ds_model,
                    base_url=ds_base,
                    api_key="",
                    tier="any",
                    priority=10,
                    thinking=False,
                    max_retries=0,
                )
            )

        return cls(endpoints=endpoints)
