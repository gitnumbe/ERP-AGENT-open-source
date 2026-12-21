"""可插拔云端 MicroVM（E2B）沙箱适配器。

继承 deepagents.backends.sandbox.BaseSandbox，对齐项目已有 SandboxBackendProxy
热替换协议，支持：
1. 云端独立微虚拟机内核隔离（Firecracker/KVM 级别），零宿主机逃逸风险；
2. 无额外 SDK 强依赖（内置轻量 HttpxE2BTransport REST 适配器）；
3. 内置确定性 InMemoryMockE2BTransport 供离线单测与 CI 零成本验证；
4. 严格 Fail-Closed：缺少 E2B_API_KEY 或云端异常时拒绝回退宿主机 Shell；
5. 路径穿越拦截（拒绝 '..'）、输出长度截断保护与按用户隔离的生命周期管理。
"""
from __future__ import annotations

import os
import posixpath
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

from deepagents.backends.sandbox import (
    BaseSandbox,
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
)

from ..log_utils import sandbox_logger


class E2BConfigError(RuntimeError):
    """缺少 E2B_API_KEY 或云端 MicroVM 配置无效。"""


@dataclass(frozen=True)
class E2BConfig:
    api_key: str
    api_url: str = "https://api.e2b.dev"
    template: str = "base"
    timeout_seconds: int = 300
    work_dir: str = "/workspace"
    max_output_chars: int = 64000

    @classmethod
    def from_env(cls) -> "E2BConfig":
        api_key = (os.getenv("E2B_API_KEY") or "").strip()
        if not api_key:
            raise E2BConfigError("E2B_API_KEY is not configured")
        raw_timeout = (os.getenv("E2B_SANDBOX_TIMEOUT_SECONDS") or "300").strip()
        try:
            timeout_s = max(30, int(raw_timeout))
        except ValueError:
            timeout_s = 300
        return cls(
            api_key=api_key,
            api_url=(os.getenv("E2B_API_URL") or "https://api.e2b.dev").rstrip("/"),
            template=(os.getenv("E2B_TEMPLATE") or "base").strip() or "base",
            timeout_seconds=timeout_s,
            work_dir=(os.getenv("SANDBOX_WORK_DIR") or "/workspace").strip() or "/workspace",
        )


class E2BTransport(Protocol):
    def create_sandbox(self, template: str, timeout_seconds: int, metadata: Dict[str, str]) -> str: ...
    def run_command(self, sandbox_id: str, command: str, work_dir: str, timeout: int) -> Tuple[int, str]: ...
    def write_file(self, sandbox_id: str, path: str, content: bytes) -> None: ...
    def read_file(self, sandbox_id: str, path: str) -> Optional[bytes]: ...
    def ping(self, sandbox_id: str) -> bool: ...
    def kill_sandbox(self, sandbox_id: str) -> None: ...


class HttpxE2BTransport:
    """轻量 REST 传输层（零额外 pip 依赖，严禁在日志中打印 api_key）。"""

    def __init__(self, config: E2BConfig, timeout: float = 30.0) -> None:
        self.config = config
        self.timeout = float(timeout)

    def _headers(self) -> Dict[str, str]:
        return {
            "X-API-Key": self.config.api_key,
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }

    def create_sandbox(self, template: str, timeout_seconds: int, metadata: Dict[str, str]) -> str:
        import httpx

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.config.api_url}/sandboxes",
                headers=self._headers(),
                json={"templateID": template, "timeout": timeout_seconds, "metadata": metadata},
            )
            resp.raise_for_status()
            data = resp.json()
            sid = str(data.get("sandboxID") or data.get("sandboxId") or data.get("id") or "")
            if not sid:
                raise RuntimeError("E2B create_sandbox returned empty sandbox ID")
            return sid

    def run_command(self, sandbox_id: str, command: str, work_dir: str, timeout: int) -> Tuple[int, str]:
        import httpx

        with httpx.Client(timeout=max(self.timeout, float(timeout) + 5.0)) as client:
            resp = client.post(
                f"{self.config.api_url}/sandboxes/{sandbox_id}/commands",
                headers=self._headers(),
                json={"cmd": command, "cwd": work_dir, "timeout": timeout},
            )
            resp.raise_for_status()
            data = resp.json()
            exit_code = int(data.get("exitCode", data.get("exit_code", 0)))
            stdout = str(data.get("stdout") or "")
            stderr = str(data.get("stderr") or "")
            combined = stdout + (("\n" + stderr) if stderr.strip() else "")
            return exit_code, combined

    def write_file(self, sandbox_id: str, path: str, content: bytes) -> None:
        import httpx

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.put(
                f"{self.config.api_url}/sandboxes/{sandbox_id}/files",
                headers={"X-API-Key": self.config.api_key, "Authorization": f"Bearer {self.config.api_key}"},
                params={"path": path},
                content=content,
            )
            resp.raise_for_status()

    def read_file(self, sandbox_id: str, path: str) -> Optional[bytes]:
        import httpx

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(
                f"{self.config.api_url}/sandboxes/{sandbox_id}/files",
                headers={"X-API-Key": self.config.api_key, "Authorization": f"Bearer {self.config.api_key}"},
                params={"path": path},
            )
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp.content

    def ping(self, sandbox_id: str) -> bool:
        try:
            code, _ = self.run_command(sandbox_id, "echo ok", self.config.work_dir, 5)
            return code == 0
        except Exception:
            return False

    def kill_sandbox(self, sandbox_id: str) -> None:
        import httpx

        try:
            with httpx.Client(timeout=10.0) as client:
                client.delete(
                    f"{self.config.api_url}/sandboxes/{sandbox_id}",
                    headers=self._headers(),
                )
        except Exception as exc:
            sandbox_logger.warning("Failed to kill E2B sandbox %s: %s", sandbox_id, type(exc).__name__)


class InMemoryMockE2BTransport:
    """确定性内存 MicroVM 模拟器（零网络依赖，支持故障注入测试）。"""

    def __init__(self, command_handler: Optional[Callable[[str, str, str], Tuple[int, str]]] = None) -> None:
        self._lock = threading.RLock()
        self._command_handler = command_handler
        self._files: Dict[str, Dict[str, bytes]] = {}
        self._alive: Dict[str, bool] = {}
        self._metadata: Dict[str, Dict[str, str]] = {}
        self.killed: List[str] = []

    def create_sandbox(self, template: str, timeout_seconds: int, metadata: Dict[str, str]) -> str:
        sid = f"sbx-{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._files[sid] = {}
            self._alive[sid] = True
            self._metadata[sid] = dict(metadata)
        return sid

    def fail_sandbox(self, sandbox_id: str) -> None:
        """注入云端 MicroVM 崩溃状态，供热替换重建测试使用。"""
        with self._lock:
            if sandbox_id in self._alive:
                self._alive[sandbox_id] = False

    def run_command(self, sandbox_id: str, command: str, work_dir: str, timeout: int) -> Tuple[int, str]:
        with self._lock:
            if not self._alive.get(sandbox_id):
                raise RuntimeError(f"E2B sandbox {sandbox_id} is dead")
        if self._command_handler is not None:
            return self._command_handler(sandbox_id, command, work_dir)
        return 0, f"[mock-e2b:{sandbox_id}] {command}"

    def write_file(self, sandbox_id: str, path: str, content: bytes) -> None:
        with self._lock:
            if not self._alive.get(sandbox_id):
                raise RuntimeError(f"E2B sandbox {sandbox_id} is dead")
            self._files[sandbox_id][path] = bytes(content)

    def read_file(self, sandbox_id: str, path: str) -> Optional[bytes]:
        with self._lock:
            if not self._alive.get(sandbox_id):
                raise RuntimeError(f"E2B sandbox {sandbox_id} is dead")
            return self._files[sandbox_id].get(path)

    def ping(self, sandbox_id: str) -> bool:
        with self._lock:
            return bool(self._alive.get(sandbox_id, False))

    def kill_sandbox(self, sandbox_id: str) -> None:
        with self._lock:
            self._alive[sandbox_id] = False
            self._files.pop(sandbox_id, None)
            self.killed.append(sandbox_id)


def _validate_sandbox_path(raw_path: str) -> str:
    """规范化 POSIX 沙箱路径并阻断 '..' 路径穿越。"""
    candidate = str(raw_path or "").replace("\\", "/").strip()
    if not candidate or "\x00" in candidate:
        raise ValueError("unsafe_path")
    parts = [p for p in candidate.split("/") if p]
    if ".." in parts:
        raise ValueError("unsafe_path")
    normalized = posixpath.normpath("/" + "/".join(parts)) if candidate.startswith("/") else posixpath.normpath("/".join(parts))
    if normalized == ".." or normalized.startswith("../") or "/../" in normalized:
        raise ValueError("unsafe_path")
    return normalized


class E2BMicroVMSandbox(BaseSandbox):
    """兼容 deepagents BaseSandbox 与 SandboxBackendProxy 的云端 MicroVM 实例。"""

    def __init__(
        self,
        *,
        sandbox_id: str,
        user_id: str,
        transport: E2BTransport,
        work_dir: str = "/workspace",
        default_timeout: int = 120,
        max_output_chars: int = 64000,
    ) -> None:
        self._sandbox_id = sandbox_id
        self._user_id = user_id
        self._transport = transport
        self._work_dir = work_dir
        self._default_timeout = default_timeout
        self._max_output_chars = max_output_chars
        self._destroyed = False

    @property
    def id(self) -> str:
        return self._sandbox_id

    @property
    def container_id(self) -> str:
        return self._sandbox_id

    @property
    def container_name(self) -> str:
        return f"e2b-{self._user_id}-{self._sandbox_id[:8]}"

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        if self._destroyed:
            return ExecuteResponse(output="[E2B 沙箱已销毁]", exit_code=126, truncated=False)
        try:
            eff_timeout = int(timeout) if timeout is not None else self._default_timeout
            exit_code, output = self._transport.run_command(
                self._sandbox_id, command, self._work_dir, eff_timeout
            )
            truncated = False
            if len(output) > self._max_output_chars:
                output = output[: self._max_output_chars]
                truncated = True
            return ExecuteResponse(output=output, exit_code=exit_code, truncated=truncated)
        except Exception as exc:
            return ExecuteResponse(
                output=f"[E2B 执行异常] {type(exc).__name__}",
                exit_code=-1,
                truncated=False,
            )

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        responses: list[FileUploadResponse] = []
        for path, content in files:
            try:
                safe_path = _validate_sandbox_path(path)
            except ValueError:
                responses.append(FileUploadResponse(path=path, error="unsafe_path"))
                continue
            try:
                if self._destroyed:
                    raise RuntimeError("sandbox destroyed")
                self._transport.write_file(self._sandbox_id, safe_path, bytes(content))
                responses.append(FileUploadResponse(path=path, error=None))
            except Exception:
                responses.append(FileUploadResponse(path=path, error="upload_failed"))
        return responses

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses: list[FileDownloadResponse] = []
        for path in paths:
            try:
                safe_path = _validate_sandbox_path(path)
            except ValueError:
                responses.append(FileDownloadResponse(path=path, content=None, error="unsafe_path"))
                continue
            try:
                if self._destroyed:
                    raise RuntimeError("sandbox destroyed")
                data = self._transport.read_file(self._sandbox_id, safe_path)
                if data is None:
                    responses.append(FileDownloadResponse(path=path, content=None, error="file_not_found"))
                else:
                    responses.append(FileDownloadResponse(path=path, content=data, error=None))
            except Exception:
                responses.append(FileDownloadResponse(path=path, content=None, error="download_failed"))
        return responses

    def write_file(self, path: str, content: bytes | str) -> None:
        raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        res = self.upload_files([(path, raw)])
        if res and res[0].error:
            raise ValueError(f"E2B write_file failed for {path}: {res[0].error}")

    def read_file_bytes(self, path: str) -> bytes:
        res = self.download_files([path])
        if not res or res[0].error or res[0].content is None:
            raise FileNotFoundError(f"E2B read_file_bytes failed for {path}: {res[0].error if res else 'unknown'}")
        return res[0].content

    def ping(self) -> bool:
        if self._destroyed:
            return False
        return bool(self._transport.ping(self._sandbox_id))

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        self._transport.kill_sandbox(self._sandbox_id)


class E2BSandboxManager:
    """按用户隔离的云端 MicroVM 生命周期管理器（支持重建、健康检查与空闲回收）。"""

    def __init__(
        self,
        *,
        transport: Optional[E2BTransport] = None,
        config: Optional[E2BConfig] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._transport = transport
        self._config = config
        self._clock = clock
        self._lock = threading.RLock()
        self._sandboxes: Dict[str, E2BMicroVMSandbox] = {}
        self._last_active: Dict[str, float] = {}

    def _ensure_backend(self) -> Tuple[E2BTransport, str, int, str, int]:
        if self._transport is not None:
            cfg = self._config
            return (
                self._transport,
                cfg.template if cfg else "base",
                cfg.timeout_seconds if cfg else 300,
                cfg.work_dir if cfg else "/workspace",
                cfg.max_output_chars if cfg else 64000,
            )
        cfg = self._config or E2BConfig.from_env()
        self._config = cfg
        self._transport = HttpxE2BTransport(cfg)
        return self._transport, cfg.template, cfg.timeout_seconds, cfg.work_dir, cfg.max_output_chars

    def get_sandbox(self, user_id: str) -> E2BMicroVMSandbox:
        uid = user_id or "default_user"
        with self._lock:
            existing = self._sandboxes.get(uid)
            if existing is not None and existing.ping():
                self._last_active[uid] = self._clock()
                return existing
            if existing is not None:
                existing.destroy()
            transport, template, timeout_s, work_dir, max_chars = self._ensure_backend()
            sid = transport.create_sandbox(template, timeout_s, {"user_id": uid})
            sbx = E2BMicroVMSandbox(
                sandbox_id=sid,
                user_id=uid,
                transport=transport,
                work_dir=work_dir,
                max_output_chars=max_chars,
            )
            self._sandboxes[uid] = sbx
            self._last_active[uid] = self._clock()
            sandbox_logger.info("E2B MicroVM sandbox provisioned for user=%s id=%s", uid, sid)
            return sbx

    def rebuild_sandbox(self, user_id: str) -> E2BMicroVMSandbox:
        uid = user_id or "default_user"
        with self._lock:
            old = self._sandboxes.pop(uid, None)
            if old is not None:
                old.destroy()
            return self.get_sandbox(uid)

    def release_sandbox(self, user_id: str) -> None:
        uid = user_id or "default_user"
        with self._lock:
            old = self._sandboxes.pop(uid, None)
            self._last_active.pop(uid, None)
            if old is not None:
                old.destroy()

    def health_check(self, user_id: str) -> bool:
        with self._lock:
            sbx = self._sandboxes.get(user_id or "default_user")
            return bool(sbx and sbx.ping())

    def cleanup_idle_sandboxes(self, idle_seconds: float = 1800.0) -> int:
        now = self._clock()
        removed = 0
        with self._lock:
            stale = [
                uid
                for uid, ts in self._last_active.items()
                if (now - ts) >= idle_seconds
            ]
            for uid in stale:
                sbx = self._sandboxes.pop(uid, None)
                self._last_active.pop(uid, None)
                if sbx is not None:
                    sbx.destroy()
                    removed += 1
        return removed


e2b_sandbox_manager = E2BSandboxManager()
