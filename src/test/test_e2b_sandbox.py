"""离线单元测试：可插拔云端 MicroVM（E2B）沙箱适配器与 Fail-Closed 保障。"""
from __future__ import annotations

import unittest
from unittest.mock import patch

from src.agent.backends import sandbox_factory, sandbox_status
from src.agent.backends.e2b_sandbox import (
    E2BConfig,
    E2BMicroVMSandbox,
    E2BSandboxManager,
    InMemoryMockE2BTransport,
)
from src.agent.backends.sandbox_proxy import SandboxBackendProxy
from src.agent.backends.unavailable_sandbox import UnavailableSandboxBackend


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class E2BSandboxTests(unittest.TestCase):
    def tearDown(self):
        sandbox_status.reset_for_tests()

    def test_e2b_sandbox_execute_upload_download_and_output_truncation(self):
        transport = InMemoryMockE2BTransport(
            command_handler=lambda sid, cmd, cwd: (0, "X" * 500) if cmd == "big" else (0, f"ok:{cwd}:{cmd}")
        )
        sid = transport.create_sandbox("base", 300, {"user_id": "alice"})
        sbx = E2BMicroVMSandbox(
            sandbox_id=sid,
            user_id="alice",
            transport=transport,
            work_dir="/workspace",
            max_output_chars=120,
        )
        self.assertEqual(sbx.execute("echo hi").output, "ok:/workspace:echo hi")
        big_res = sbx.execute("big")
        self.assertTrue(big_res.truncated)
        self.assertEqual(len(big_res.output), 120)

        up = sbx.upload_files([("/workspace/report.txt", b"hello-e2b")])
        self.assertIsNone(up[0].error)
        down = sbx.download_files(["/workspace/report.txt", "/workspace/missing.txt"])
        self.assertEqual(down[0].content, b"hello-e2b")
        self.assertIsNone(down[0].error)
        self.assertEqual(down[1].error, "file_not_found")

        # 销毁后拒绝继续执行
        sbx.destroy()
        self.assertFalse(sbx.ping())
        self.assertEqual(sbx.execute("echo hi").exit_code, 126)

    def test_e2b_sandbox_blocks_path_traversal_on_file_ops(self):
        transport = InMemoryMockE2BTransport()
        sid = transport.create_sandbox("base", 300, {"user_id": "alice"})
        sbx = E2BMicroVMSandbox(sandbox_id=sid, user_id="alice", transport=transport)

        up = sbx.upload_files([("/workspace/../../etc/cron.d/evil", b"boom")])
        self.assertEqual(up[0].error, "unsafe_path")
        down = sbx.download_files(["../../etc/passwd"])
        self.assertEqual(down[0].error, "unsafe_path")
        self.assertIsNone(down[0].content)

    def test_e2b_manager_tenant_isolation_and_proxy_hot_swap_rebuild(self):
        clock = FakeClock()
        transport = InMemoryMockE2BTransport()
        manager = E2BSandboxManager(transport=transport, clock=clock)

        alice_sbx = manager.get_sandbox("alice")
        bob_sbx = manager.get_sandbox("bob")
        self.assertNotEqual(alice_sbx.id, bob_sbx.id)

        # 通过 Proxy 模拟云端 VM 崩溃后的热替换重建
        proxy = SandboxBackendProxy(alice_sbx)
        old_id = proxy.id
        transport.fail_sandbox(old_id)
        self.assertFalse(proxy.ping())

        rebuilt = manager.rebuild_sandbox("alice")
        proxy.replace_backend(rebuilt)
        self.assertNotEqual(proxy.id, old_id)
        self.assertTrue(proxy.ping())
        self.assertEqual(proxy.generation, 1)
        self.assertIn(old_id, transport.killed)

        # 空闲回收只清理过期租户
        clock.advance(1000)
        _ = manager.get_sandbox("alice")  # 续期 alice
        clock.advance(1000)
        reclaimed = manager.cleanup_idle_sandboxes(idle_seconds=1500)
        self.assertEqual(reclaimed, 1)
        self.assertTrue(manager.health_check("alice"))
        self.assertFalse(manager.health_check("bob"))

    def test_e2b_missing_api_key_fails_closed_to_unavailable_never_host_shell(self):
        manager = E2BSandboxManager()
        with (
            patch.dict(
                "os.environ",
                {"SANDBOX_BACKEND": "e2b", "E2B_API_KEY": "", "SANDBOX_ALLOW_LOCAL_FALLBACK": "false"},
            ),
            patch("src.agent.backends.e2b_sandbox.e2b_sandbox_manager", manager),
        ):
            backend, managed, mgr = sandbox_factory.select_execution_backend("alice")
            self.assertFalse(managed)
            self.assertIsNone(mgr)
            self.assertIsInstance(backend, UnavailableSandboxBackend)
            self.assertEqual(backend.execute("whoami").exit_code, 126)
            status = sandbox_status.snapshot()
            self.assertEqual(status["mode"], "unavailable")
            self.assertFalse(status["local_fallback"])

    def test_sandbox_factory_selects_e2b_and_reports_microvm_health_status(self):
        transport = InMemoryMockE2BTransport()
        mock_manager = E2BSandboxManager(
            transport=transport,
            config=E2BConfig(api_key="dummy-key"),
        )
        with (
            patch.dict("os.environ", {"SANDBOX_BACKEND": "e2b", "E2B_API_KEY": "dummy-key"}),
            patch("src.agent.backends.e2b_sandbox.e2b_sandbox_manager", mock_manager),
        ):
            backend, managed, mgr = sandbox_factory.select_execution_backend("carol")
            self.assertTrue(managed)
            self.assertIs(mgr, mock_manager)
            self.assertIsInstance(backend, SandboxBackendProxy)
            self.assertTrue(backend.container_name.startswith("e2b-carol-"))
            status = sandbox_status.snapshot()
            self.assertEqual(status["status"], "ok")
            self.assertEqual(status["mode"], "e2b")
            self.assertEqual(status["seccomp"], "microvm_kvm_isolation")
            self.assertFalse(status["local_fallback"])


if __name__ == "__main__":
    unittest.main()
