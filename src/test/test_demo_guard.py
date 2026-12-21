"""离线单元测试：公网演示访问口令与滑动窗口限流中间件。"""
from __future__ import annotations

import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api_view.demo_guard import DemoProtectionMiddleware


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_app(*, access_token: str = "", rate_limit_rpm: int = 0, clock=None) -> FastAPI:
    app = FastAPI()
    kwargs = {"access_token": access_token, "rate_limit_rpm": rate_limit_rpm}
    if clock is not None:
        kwargs["clock"] = clock
    app.add_middleware(DemoProtectionMiddleware, **kwargs)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/ping")
    def api_ping():
        return {"ok": True}

    @app.post("/api/chat")
    def api_chat():
        return {"reply": "ok"}

    return app


class DemoGuardTests(unittest.TestCase):
    def test_disabled_by_default_allows_everything(self):
        client = TestClient(_make_app(access_token="", rate_limit_rpm=0))
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertEqual(client.get("/api/ping").status_code, 200)
        for _ in range(5):
            self.assertEqual(client.post("/api/chat").status_code, 200)

    def test_access_token_protects_api_and_bypasses_health(self):
        client = TestClient(_make_app(access_token="demo-secret-123"))
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertEqual(client.get("/api/ping").status_code, 401)
        self.assertEqual(client.get("/api/ping", headers={"X-Demo-Token": "wrong"}).status_code, 401)
        self.assertEqual(client.get("/api/ping", headers={"X-Demo-Token": "demo-secret-123"}).status_code, 200)
        self.assertEqual(client.get("/api/ping?demo_token=demo-secret-123").status_code, 200)

    def test_sliding_window_rate_limit_on_mutating_requests(self):
        clock = FakeClock()
        client = TestClient(_make_app(rate_limit_rpm=2, clock=clock))
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertEqual(client.get("/api/ping").status_code, 200)
        self.assertEqual(client.post("/api/chat").status_code, 200)
        self.assertEqual(client.post("/api/chat").status_code, 200)
        blocked = client.post("/api/chat")
        self.assertEqual(blocked.status_code, 429)
        self.assertEqual(blocked.headers.get("retry-after"), "60")

        # 61 秒后窗口滑过，恢复正常放行
        clock.advance(61.0)
        self.assertEqual(client.post("/api/chat").status_code, 200)


if __name__ == "__main__":
    unittest.main()
