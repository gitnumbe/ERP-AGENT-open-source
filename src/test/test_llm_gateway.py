"""离线故障注入单元测试：多供应商熔断 LLM 网关（零网络依赖）。"""
from __future__ import annotations

import asyncio
import unittest
from unittest.mock import patch

from src.agent import config as agent_config
from src.agent.llm_gateway import (
    AllProvidersUnavailableError,
    CircuitState,
    GatewayModelClient,
    MultiProviderLLMGateway,
    ProviderCircuitBreaker,
    ProviderEndpoint,
)


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeChatModel:
    """可记录调用、transform 重放与按需抛错的离线模型桩。"""

    def __init__(self, name: str, *, fail_times: int = 0, error: Exception | None = None, reply: str = "") -> None:
        self.name = name
        self.fail_times = fail_times
        self.error = error or RuntimeError(f"{name} boom")
        self.reply = reply or f"reply-from-{name}"
        self.calls = 0
        self.transforms: list[tuple[str, tuple, dict]] = []

    def bind(self, **kwargs):
        self.transforms.append(("bind", (), kwargs))
        return self

    def bind_tools(self, tools, **kwargs):
        self.transforms.append(("bind_tools", (tools,), kwargs))
        return self

    def with_structured_output(self, schema, **kwargs):
        self.transforms.append(("with_structured_output", (schema,), kwargs))
        return self

    def invoke(self, input, **kwargs):
        self.calls += 1
        if self.fail_times > 0:
            self.fail_times -= 1
            raise self.error
        return f"{self.reply}|transforms={len(self.transforms)}"

    async def ainvoke(self, input, **kwargs):
        return self.invoke(input, **kwargs)


class LLMGatewayTests(unittest.TestCase):
    def test_circuit_breaker_closed_open_half_open_recovery(self):
        clock = FakeClock()
        cb = ProviderCircuitBreaker(
            failure_threshold=2,
            recovery_timeout_seconds=10.0,
            half_open_max_probes=1,
            clock=clock,
        )
        self.assertEqual(cb.state(), CircuitState.CLOSED)
        self.assertTrue(cb.allow_request())

        # 连续 2 次失败 -> 触发 OPEN
        cb.record_failure("TimeoutError")
        self.assertEqual(cb.state(), CircuitState.CLOSED)
        cb.record_failure("TimeoutError")
        self.assertEqual(cb.state(), CircuitState.OPEN)
        self.assertFalse(cb.allow_request())

        # 冷却期未过 -> 依然拒绝
        clock.advance(5.0)
        self.assertFalse(cb.allow_request())

        # 冷却期到达 -> 进入 HALF_OPEN，只放行 1 个探测请求
        clock.advance(5.1)
        self.assertTrue(cb.allow_request())
        self.assertEqual(cb.state(), CircuitState.HALF_OPEN)
        self.assertFalse(cb.allow_request())

        # 探测失败 -> 立刻重回 OPEN
        cb.record_failure("HTTPStatusError")
        self.assertEqual(cb.state(), CircuitState.OPEN)
        self.assertEqual(cb.snapshot()["trip_count"], 2)

        # 再次冷却 -> 探测成功 -> 恢复 CLOSED
        clock.advance(11.0)
        self.assertTrue(cb.allow_request())
        cb.record_success()
        self.assertEqual(cb.state(), CircuitState.CLOSED)
        self.assertEqual(cb.snapshot()["failure_count"], 0)

    def test_primary_failure_triggers_automatic_failover_sync_and_async(self):
        ep1 = ProviderEndpoint(name="primary", provider="deepseek", model="m1", tier="any", priority=1)
        ep2 = ProviderEndpoint(name="backup", provider="openai_compat", model="m2", tier="any", priority=2)
        models = {
            "primary": FakeChatModel("primary", fail_times=10),
            "backup": FakeChatModel("backup"),
        }
        gw = MultiProviderLLMGateway([ep1, ep2], model_factory=lambda ep: models[ep.name])
        client = gw.get_model("reasoning")

        out_sync = client.invoke("hello")
        self.assertIn("reply-from-backup", out_sync)
        out_async = asyncio.run(client.ainvoke("hello"))
        self.assertIn("reply-from-backup", out_async)

        report = gw.health_report()
        self.assertEqual(report["stats"]["fallback_calls"], 2)
        self.assertEqual(models["primary"].calls, 2)
        self.assertEqual(models["backup"].calls, 2)

    def test_open_circuit_fast_skips_dead_primary_zero_wait(self):
        clock = FakeClock()
        ep1 = ProviderEndpoint(name="primary", provider="deepseek", model="m1", tier="any", priority=1)
        ep2 = ProviderEndpoint(name="backup", provider="openai_compat", model="m2", tier="any", priority=2)
        models = {
            "primary": FakeChatModel("primary", fail_times=99),
            "backup": FakeChatModel("backup"),
        }
        gw = MultiProviderLLMGateway(
            [ep1, ep2],
            failure_threshold=2,
            recovery_timeout_seconds=60.0,
            clock=clock,
            model_factory=lambda ep: models[ep.name],
        )
        client = gw.get_model("reasoning")
        # 前两次打挂 primary -> 触发 OPEN
        self.assertIn("reply-from-backup", client.invoke("q1"))
        self.assertIn("reply-from-backup", client.invoke("q2"))
        self.assertEqual(models["primary"].calls, 2)
        self.assertEqual(gw.health_report()["endpoints"]["primary"]["circuit"]["state"], "open")

        # 第 3、4 次必须零等待直接跳过 primary
        self.assertIn("reply-from-backup", client.invoke("q3"))
        self.assertIn("reply-from-backup", client.invoke("q4"))
        self.assertEqual(models["primary"].calls, 2)
        self.assertEqual(gw.health_report()["stats"]["open_circuit_skips"], 2)

    def test_tiered_routing_separates_fast_and_reasoning_models(self):
        ep_reason = ProviderEndpoint(name="ds-reason", provider="deepseek", model="r1", tier="reasoning", priority=1)
        ep_fast = ProviderEndpoint(name="qwen-fast", provider="openai_compat", model="q7b", tier="fast", priority=1)
        models = {
            "ds-reason": FakeChatModel("ds-reason"),
            "qwen-fast": FakeChatModel("qwen-fast"),
        }
        gw = MultiProviderLLMGateway([ep_reason, ep_fast], model_factory=lambda ep: models[ep.name])

        self.assertIn("reply-from-ds-reason", gw.get_model("reasoning").invoke("complex"))
        self.assertIn("reply-from-qwen-fast", gw.get_model("fast").invoke("route"))
        self.assertEqual(models["ds-reason"].calls, 1)
        self.assertEqual(models["qwen-fast"].calls, 1)

    def test_transforms_bind_tools_and_structured_output_preserved_across_failover(self):
        ep1 = ProviderEndpoint(name="primary", provider="deepseek", model="m1", tier="any", priority=1)
        ep2 = ProviderEndpoint(name="backup", provider="openai_compat", model="m2", tier="any", priority=2)
        models = {
            "primary": FakeChatModel("primary", fail_times=5),
            "backup": FakeChatModel("backup"),
        }
        gw = MultiProviderLLMGateway([ep1, ep2], model_factory=lambda ep: models[ep.name])
        client = gw.get_model("fast").bind(temperature=0.0).bind_tools(["lookup"]).with_structured_output(dict)

        out = client.invoke("check")
        self.assertIn("reply-from-backup|transforms=3", out)
        self.assertEqual(
            [t[0] for t in models["backup"].transforms],
            ["bind", "bind_tools", "with_structured_output"],
        )

    def test_all_providers_unavailable_raises_structured_error(self):
        ep1 = ProviderEndpoint(name="p1", provider="deepseek", model="m1", api_key="secret-should-not-leak", priority=1)
        ep2 = ProviderEndpoint(name="p2", provider="openai_compat", model="m2", api_key="secret-2", priority=2)
        models = {
            "p1": FakeChatModel("p1", fail_times=5, error=TimeoutError("timeout")),
            "p2": FakeChatModel("p2", fail_times=5, error=ConnectionError("conn")),
        }
        gw = MultiProviderLLMGateway([ep1, ep2], model_factory=lambda ep: models[ep.name])

        with self.assertRaises(AllProvidersUnavailableError) as ctx:
            gw.get_model("reasoning").invoke("hi")
        self.assertEqual(len(ctx.exception.attempts), 2)
        self.assertNotIn("secret-should-not-leak", str(ctx.exception))
        self.assertNotIn("secret-2", str(ctx.exception))

    def test_config_gateway_opt_in_preserves_backward_compatibility(self):
        # 默认关闭：保持返回原版 ChatDeepSeek
        with (
            patch.dict("os.environ", {"LLM_GATEWAY_ENABLED": "false", "DEEPSEEK_API_KEY": "sk-dummy"}),
            patch.object(agent_config, "LLM_API_KEY", "sk-dummy"),
        ):
            legacy = agent_config.get_llm(thinking=False)
            self.assertNotIsInstance(legacy, GatewayModelClient)

        # 显式开启：透明返回 GatewayModelClient
        with patch.dict("os.environ", {"LLM_GATEWAY_ENABLED": "true", "DEEPSEEK_API_KEY": "sk-dummy"}):
            agent_config.get_llm_gateway(reset=True)
            wrapped_fast = agent_config.get_llm(thinking=False)
            wrapped_reason = agent_config.get_llm(thinking=True)
            self.assertIsInstance(wrapped_fast, GatewayModelClient)
            self.assertEqual(wrapped_fast.tier, "fast")
            self.assertIsInstance(wrapped_reason, GatewayModelClient)
            self.assertEqual(wrapped_reason.tier, "reasoning")

    def test_config_get_llm_supports_openai_compat_provider(self):
        with patch.dict(
            "os.environ",
            {
                "LLM_GATEWAY_ENABLED": "false",
                "LLM_PROVIDER": "openai_compat",
                "LLM_MODEL": "Qwen/Qwen2.5-7B-Instruct",
                "LLM_BASE_URL": "https://api.siliconflow.cn/v1",
                "LLM_API_KEY": "sk-dummy-compat",
                "DEEPSEEK_API_KEY": "",
            },
        ):
            model = agent_config.get_llm(thinking=True)
            self.assertEqual(type(model).__name__, "ChatOpenAI")
            self.assertEqual(model.model_name, "Qwen/Qwen2.5-7B-Instruct")
            self.assertFalse(getattr(model, "default_headers", None))

    def test_opencode_go_session_header_injected(self):
        from src.agent.llm_gateway import build_compat_default_headers, build_langchain_model
        from src.agent.semantic_router import OpenAICompatCascadeLLM

        with patch.dict("os.environ", {"OPENCODE_SESSION_ID": "erp-test-session"}):
            self.assertEqual(
                build_compat_default_headers("https://opencode.ai/inference/go/openai/v1"),
                {"x-opencode-session": "erp-test-session"},
            )
            self.assertEqual(
                build_compat_default_headers("https://api.siliconflow.cn/v1"),
                {},
            )

            with patch.dict(
                "os.environ",
                {
                    "LLM_GATEWAY_ENABLED": "false",
                    "LLM_PROVIDER": "openai_compat",
                    "LLM_MODEL": "deepseek-v4.1-flash",
                    "LLM_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
                    "LLM_API_KEY": "oc_sk_dummy",
                    "DEEPSEEK_API_KEY": "",
                },
            ):
                model = agent_config.get_llm(thinking=True)
                self.assertEqual(model.default_headers, {"x-opencode-session": "erp-test-session"})

            ep = ProviderEndpoint(
                name="opencode-primary",
                provider="openai_compat",
                model="deepseek-v4.1-flash",
                base_url="https://opencode.ai/inference/go/openai/v1",
                api_key="oc_sk_dummy",
                extra_kwargs={"default_headers": {"X-Custom": "1"}},
            )
            gw_model = build_langchain_model(ep)
            self.assertEqual(
                gw_model.default_headers,
                {"X-Custom": "1", "x-opencode-session": "erp-test-session"},
            )

            cascade = OpenAICompatCascadeLLM(
                base_url="https://opencode.ai/inference/go/openai/v1",
                api_key="oc_sk_dummy",
                model_name="deepseek-v4.1-flash",
            )
            self.assertEqual(cascade._headers()["x-opencode-session"], "erp-test-session")


if __name__ == "__main__":
    unittest.main()
