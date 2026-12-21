"""公网演示防刷中间件（可选访问口令 + 按 IP 滑动窗口限流）。

默认全部关闭（DEMO_ACCESS_TOKEN 为空且 DEMO_RATE_LIMIT_RPM=0），
确保本地开发与现有集成测试 100% 向后兼容。
"""
from __future__ import annotations

import hmac
import os
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, Optional

from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

_BYPASS_PATHS = frozenset({"/", "/health", "/health/session", "/docs", "/openapi.json", "/redoc"})
_WRITE_OR_MUTATING_METHODS = frozenset({"POST", "PUT", "DELETE", "PATCH"})


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip() or "unknown"
    client = request.client
    return client.host if client is not None else "unknown"


class DemoProtectionMiddleware(BaseHTTPMiddleware):
    """为公网演示实例提供可选访问口令校验与每分钟写/对话请求限流。"""

    def __init__(
        self,
        app,
        *,
        access_token: Optional[str] = None,
        rate_limit_rpm: Optional[int] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(app)
        self._access_token_override = access_token
        self._rate_limit_rpm_override = rate_limit_rpm
        self._clock = clock
        self._lock = threading.RLock()
        self._buckets: Dict[str, Deque[float]] = {}

    def _effective_token(self) -> str:
        if self._access_token_override is not None:
            return self._access_token_override.strip()
        return (os.getenv("DEMO_ACCESS_TOKEN") or "").strip()

    def _effective_rpm(self) -> int:
        if self._rate_limit_rpm_override is not None:
            return max(0, int(self._rate_limit_rpm_override))
        raw = (os.getenv("DEMO_RATE_LIMIT_RPM") or "0").strip()
        try:
            return max(0, int(raw))
        except ValueError:
            return 0

    def _allow_rate(self, ip: str, rpm: int) -> bool:
        now = self._clock()
        cutoff = now - 60.0
        with self._lock:
            bucket = self._buckets.setdefault(ip, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= rpm:
                return False
            bucket.append(now)
            return True

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        method = request.method.upper()

        if path in _BYPASS_PATHS or not path.startswith("/api/") or method == "OPTIONS":
            return await call_next(request)

        # 1. 可选公网访问口令校验
        expected_token = self._effective_token()
        if expected_token:
            provided = request.headers.get("x-demo-token", "").strip()
            if not provided:
                provided = (request.query_params.get("demo_token") or "").strip()
            if not provided or not hmac.compare_digest(provided, expected_token):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Unauthorized: invalid or missing demo access token"},
                )

        # 2. 可选按 IP 滑动窗口限流（仅限制 POST/PUT/DELETE/PATCH，避免拖垮前端轮询）
        rpm = self._effective_rpm()
        if rpm > 0 and method in _WRITE_OR_MUTATING_METHODS:
            ip = _client_ip(request)
            if not self._allow_rate(ip, rpm):
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": "60"},
                    content={"detail": "Rate limit exceeded; please retry in a minute"},
                )

        return await call_next(request)
