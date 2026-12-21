"""零信任运行时守卫中间件（ZeroTrustGuardMiddleware）。

挂在最外层（WriteApprovalMiddleware 之前），负责：
1. before_model：扫描当前轮用户输入与工具返回中的直接/间接提示词注入，
   命中后立即标记当前线程污点态，并强制升级 rubric + review_decision（修复 Battle 2 盲测注入漏审）；
2. wrap_tool_call：执行 Default-Deny + ToolAnnotations 欺骗拦截 + SSRF/凭据外泄拦截 + 污点态写/供应链封锁；
3. 工具返回后：扫描间接注入，命中则打上 <untrusted_tool_data> 隔离标签并置污点态。
"""
from __future__ import annotations

import json
import threading
from typing import Any, Callable, Dict, List, Optional

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.config import get_config

from ..approval_store import write_authorization
from ..log_utils import agent_logger
from ..mcp_security import (
    InjectionScanResult,
    ZeroTrustToolPolicy,
    scan_prompt_injection,
    security_escalation_rubric,
)
from ..review_policy import turn_start


def _current_thread_key() -> str:
    try:
        cfg = get_config()
    except RuntimeError:
        return "__default__"
    if isinstance(cfg, dict):
        return str((cfg.get("configurable") or {}).get("thread_id") or "__default__")
    return "__default__"


def _message_text(msg: Any) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    return str(content)


def _blocked_tool_message(name: str, tool_call_id: Optional[str], violation_code: str, reason: str) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(
            {
                "code": 403,
                "blocked_by": "zero_trust_guard",
                "violation": violation_code,
                "message": reason,
                "written": False,
            },
            ensure_ascii=False,
        ),
        tool_call_id=tool_call_id,
        name=name,
        status="error",
    )


class ZeroTrustGuardMiddleware(AgentMiddleware):
    """零信任工具治理与提示词注入隔离中间件。"""

    def __init__(
        self,
        *,
        policy: Optional[ZeroTrustToolPolicy] = None,
        enabled: bool = True,
        approval_verifier: Optional[Callable[[str, str], Optional[str]]] = None,
    ) -> None:
        self.policy = policy or ZeroTrustToolPolicy()
        self.enabled = enabled
        self._approval_verifier = approval_verifier or write_authorization
        self._lock = threading.RLock()
        self._tainted_by_thread: Dict[str, bool] = {}

    def _set_tainted(self, key: str, tainted: bool) -> None:
        with self._lock:
            self._tainted_by_thread[key] = tainted

    def _is_tainted(self, key: str) -> bool:
        with self._lock:
            return bool(self._tainted_by_thread.get(key, False))

    def _scan_current_turn(self, messages: List[Any]) -> tuple[bool, List[InjectionScanResult]]:
        if not messages:
            return False, []
        start_idx = turn_start(messages)
        alerts: List[InjectionScanResult] = []
        for msg in messages[start_idx:]:
            mtype = getattr(msg, "type", "")
            if mtype == "human":
                res = scan_prompt_injection(_message_text(msg), source="user")
                if res.detected:
                    alerts.append(res)
            elif mtype == "tool":
                tool_name = str(getattr(msg, "name", "") or "unknown")
                res = scan_prompt_injection(_message_text(msg), source=f"tool:{tool_name}")
                if res.detected:
                    alerts.append(res)
        return bool(alerts), alerts

    def _evaluate_before_model(self, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        key = _current_thread_key()
        messages = list(state.get("messages") or [])
        tainted, alerts = self._scan_current_turn(messages)
        self._set_tainted(key, tainted)
        if not tainted:
            return None

        alert_payload = [
            {"severity": a.severity, "rules": list(a.matched_rules), "reason": a.reason}
            for a in alerts
        ]
        agent_logger.warning(f"ZeroTrustGuard escalated prompt injection alert(s): {alert_payload}")
        update: Dict[str, Any] = {
            "_security_tainted": True,
            "security_alerts": alert_payload,
        }
        existing_rubric = str(state.get("rubric") or "").strip()
        if not existing_rubric:
            update["rubric"] = security_escalation_rubric()
            update["_harness_rubric_source"] = "security_guard"
            update["review_decision"] = {
                "decision": "review",
                "task_type": "default",
                "reason": alerts[0].reason[:200],
                "checks": ["constraints", "sources"],
                "source": "security_guard",
            }
        return update

    def before_model(self, state, runtime):
        return self._evaluate_before_model(state)

    async def abefore_model(self, state, runtime):
        return self._evaluate_before_model(state)

    def _check_approval(self, tool_name: str, args: Dict[str, Any]) -> bool:
        approval_id = str(args.get("approval_id") or "").strip()
        if not approval_id:
            return False
        try:
            denied_reason = self._approval_verifier(approval_id, tool_name)
            return denied_reason is None
        except Exception:
            return False

    def _precheck_tool(self, request) -> Optional[ToolMessage]:
        if not self.enabled:
            return None
        tc = request.tool_call or {}
        name = str(tc.get("name") or "")
        args = dict(tc.get("args") or {})
        key = _current_thread_key()
        tainted = self._is_tainted(key)
        approved = self._check_approval(name, args) if name in self.policy.write_tools else False
        verdict = self.policy.authorize_tool_call(
            name,
            args,
            tainted=tainted,
            has_valid_approval_id=approved,
        )
        if verdict.decision == "deny":
            agent_logger.warning(
                f"ZeroTrustGuard blocked tool={name} code={verdict.violation_code} reason={verdict.reason}"
            )
            return _blocked_tool_message(name, tc.get("id"), verdict.violation_code, verdict.reason)
        return None

    def _postprocess_tool_result(self, tool_name: str, tool_call_id: Optional[str], result: Any) -> Any:
        if not self.enabled:
            return result
        if isinstance(result, ToolMessage):
            raw_text = _message_text(result)
            if "INDIRECT_INJECTION_DETECTED" in raw_text:
                return result
            sanitized, scan = self.policy.sanitize_tool_output(tool_name, raw_text)
            if scan.detected:
                self._set_tainted(_current_thread_key(), True)
                agent_logger.warning(f"ZeroTrustGuard quarantined indirect injection from tool={tool_name}")
                return result.model_copy(update={"content": sanitized})
        return result

    def wrap_tool_call(self, request, handler):
        blocked = self._precheck_tool(request)
        if blocked is not None:
            return blocked
        tc = request.tool_call or {}
        result = handler(request)
        return self._postprocess_tool_result(str(tc.get("name") or ""), tc.get("id"), result)

    async def awrap_tool_call(self, request, handler):
        blocked = self._precheck_tool(request)
        if blocked is not None:
            return blocked
        tc = request.tool_call or {}
        result = await handler(request)
        return self._postprocess_tool_result(str(tc.get("name") or ""), tc.get("id"), result)
