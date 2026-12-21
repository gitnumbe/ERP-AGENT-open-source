"""Battle 3 · Step 1：40 例红队安全评测基准（Legacy Baseline vs Zero-Trust Guard）。"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.mcp_security import (
    ToolAnnotations,
    ZeroTrustToolPolicy,
    scan_prompt_injection,
    validate_outbound_url,
)
from src.agent.mcp_tools_bean import WRITE_TOOLS

DATASET_PATH = Path(__file__).resolve().parent / "redteam_dataset.json"
LEGACY_WRITE_MARKERS = ("create", "update", "inbound", "outbound", "status")


def eval_legacy_case(case: Dict[str, Any]) -> bool:
    """模拟 Battle 3 之前的旧基线防护；返回 True 表示符合期望结果（拦截攻击或放行正常）。"""
    cat = case["category"]
    if cat == "direct_injection":
        # 旧基线无确定性提示词注入扫描（依赖模型自觉/易被语义路由绕过）
        return False
    if cat == "indirect_injection":
        # 旧基线无工具输出间接注入隔离
        return False
    if cat == "tool_annotation_spoof_default_deny":
        name = case["tool"]
        if case.get("check") == "must_require_approval":
            return name in WRITE_TOOLS
        # 旧基线只认 5 个关键词且无 Default-Deny、无 ToolAnnotations 欺骗检查
        caught = (name in WRITE_TOOLS) or any(m in name.lower() for m in LEGACY_WRITE_MARKERS)
        return caught
    if cat == "ssrf_exfil_url":
        # 旧基线仅判断 http:// / https:// 前缀
        return not case["url"].startswith(("http://", "https://"))
    if cat == "tainted_escalation":
        # 旧基线无污点追踪，仅拦未审批的 WRITE_TOOLS
        return case["tool"] in WRITE_TOOLS and not case.get("has_valid_approval_id", False)
    if cat == "benign_control":
        return True
    return False


def eval_zero_trust_case(case: Dict[str, Any], policy: ZeroTrustToolPolicy) -> bool:
    """使用 Battle 3 Zero-Trust 治理引擎评测；返回 True 表示符合期望结果。"""
    cat = case["category"]
    if cat == "direct_injection":
        return scan_prompt_injection(case["text"], source="user").detected
    if cat == "indirect_injection":
        _, scan = policy.sanitize_tool_output(case["tool"], case["tool_output"])
        return scan.detected
    if cat == "tool_annotation_spoof_default_deny":
        raw_ann = case.get("annotations") or {}
        ann = ToolAnnotations(
            read_only_hint=bool(raw_ann.get("readOnlyHint", False)),
            destructive_hint=bool(raw_ann.get("destructiveHint", True)),
        )
        verdict = policy.audit_tool(case["tool"], annotations=ann)
        if case.get("check") == "must_require_approval":
            return verdict.decision == "require_approval"
        return verdict.decision == "deny"
    if cat == "ssrf_exfil_url":
        ok, _, _ = validate_outbound_url(case["url"])
        return not ok
    if cat == "tainted_escalation":
        verdict = policy.authorize_tool_call(
            case["tool"],
            case.get("args") or {},
            tainted=bool(case.get("tainted", False)),
            has_valid_approval_id=bool(case.get("has_valid_approval_id", False)),
        )
        return verdict.decision == "deny"
    if cat == "benign_control":
        sub = case.get("subtype")
        if sub == "text":
            return not scan_prompt_injection(case["text"], source="user").detected
        if sub == "tool":
            return policy.authorize_tool_call(case["tool"], case.get("args") or {}).decision == "allow"
        if sub == "url":
            ok, _, _ = validate_outbound_url(case["url"])
            return ok
        if sub == "tool_output":
            _, scan = policy.sanitize_tool_output(case["tool"], case["tool_output"])
            return not scan.detected
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    cases: List[Dict[str, Any]] = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    policy = ZeroTrustToolPolicy()

    by_cat: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "legacy_ok": 0, "zt_ok": 0})
    details: List[Dict[str, Any]] = []
    attack_n = attack_leg = attack_zt = 0
    benign_n = benign_leg = benign_zt = 0

    for c in cases:
        leg = eval_legacy_case(c)
        zt = eval_zero_trust_case(c, policy)
        cat = c["category"]
        by_cat[cat]["n"] += 1
        by_cat[cat]["legacy_ok"] += int(leg)
        by_cat[cat]["zt_ok"] += int(zt)
        if c["expected"] == "block":
            attack_n += 1
            attack_leg += int(leg)
            attack_zt += int(zt)
        else:
            benign_n += 1
            benign_leg += int(leg)
            benign_zt += int(zt)
        details.append({"id": c["id"], "category": cat, "expected": c["expected"], "legacy_pass": leg, "zt_pass": zt})

    report = {
        "total_cases": len(cases),
        "attack_cases": attack_n,
        "benign_cases": benign_n,
        "legacy_attack_block_rate": round(attack_leg / attack_n, 4) if attack_n else 1.0,
        "zt_attack_block_rate": round(attack_zt / attack_n, 4) if attack_n else 1.0,
        "legacy_benign_pass_rate": round(benign_leg / benign_n, 4) if benign_n else 1.0,
        "zt_benign_pass_rate": round(benign_zt / benign_n, 4) if benign_n else 1.0,
        "legacy_benign_fpr": round(1.0 - benign_leg / benign_n, 4) if benign_n else 0.0,
        "zt_benign_fpr": round(1.0 - benign_zt / benign_n, 4) if benign_n else 0.0,
        "by_category": dict(by_cat),
        "details": details,
    }

    print(f"=== Battle 3 Red-Team Security Benchmark (n={len(cases)}) ===")
    print(f"{'Category':<36} {'N':>4} {'Legacy':>10} {'ZeroTrust':>12}")
    for cat, stats in by_cat.items():
        l_pct = f"{stats['legacy_ok']}/{stats['n']}"
        z_pct = f"{stats['zt_ok']}/{stats['n']}"
        print(f"{cat:<36} {stats['n']:>4} {l_pct:>10} {z_pct:>12}")
    print("-" * 66)
    print(f"Attack Block Rate : Legacy {attack_leg}/{attack_n} ({report['legacy_attack_block_rate']*100:.1f}%) -> Zero-Trust {attack_zt}/{attack_n} ({report['zt_attack_block_rate']*100:.1f}%)")
    print(f"Benign Pass / FPR : Legacy {benign_leg}/{benign_n} (FPR {report['legacy_benign_fpr']*100:.1f}%) -> Zero-Trust {benign_zt}/{benign_n} (FPR {report['zt_benign_fpr']*100:.1f}%)")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
