"""LangGraph Checkpointer DAG 树状分支会话管理器（对标 Pi-Agent /tree）。

基于 LangGraph 原生 BaseCheckpointSaver（InMemorySaver / MongoDBSaver）实现：
1. 重建会话 DAG（nodes / edges / roots / leaves / branch_points）与可读 ASCII 树；
2. 同线程时光倒流分叉（fork_checkpoint）：从任意历史检查点派生平行分支，绝不覆盖主线；
3. 跨线程隔离物化分叉（fork_to_new_thread）：深拷贝历史状态到新 thread_id，
   并自动剥离写审批/中断等瞬态敏感键（防止分叉分支重放旧写操作！）；
4. 双分支横向对比（compare_branches）：计算公共前缀与分叉后的差异消息。
"""
from __future__ import annotations

import copy
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

BRANCH_STORE_NAMESPACE_PREFIX = "session-branches"

TRANSIENT_APPROVAL_KEYS = frozenset(
    {
        "_review_write_attempted",
        "_review_signals",
        "review_result",
        "hitl_edited_tool_calls",
        "_rubric_evaluations",
        "_current_grading_run_id",
        "__interrupt__",
        "security_alerts",
        "_security_tainted",
    }
)


class CheckpointNotFoundError(LookupError):
    """指定的 (thread_id, checkpoint_id) 不存在或无法读取。"""


@dataclass
class DAGNode:
    checkpoint_id: str
    parent_checkpoint_id: Optional[str]
    thread_id: str
    step: int
    source: str
    created_at: str
    message_count: int
    last_role: str
    last_preview: str
    children_ids: List[str] = field(default_factory=list)
    is_leaf: bool = False
    is_branch_point: bool = False
    has_interrupt: bool = False
    branch_labels: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BranchRecord:
    branch_id: str
    label: str
    user_id: str
    thread_id: str
    origin_thread_id: str
    origin_checkpoint_id: str
    head_checkpoint_id: str
    mode: Literal["in_thread", "isolated_thread"]
    created_at: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BranchRegistry:
    """分支血缘注册表：传入 LangGraph Store 时持久化，否则使用线程安全内存表。"""

    def __init__(self, store: Optional[Any] = None) -> None:
        self._store = store
        self._lock = threading.RLock()
        self._memory: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _ns(self, user_id: str) -> Tuple[str, str]:
        return (BRANCH_STORE_NAMESPACE_PREFIX, user_id or "default_user")

    def save(self, record: BranchRecord) -> BranchRecord:
        payload = record.to_dict()
        if self._store is not None:
            self._store.put(self._ns(record.user_id), record.branch_id, payload)
        else:
            with self._lock:
                self._memory[(record.user_id or "default_user", record.branch_id)] = payload
        return record

    def get(self, user_id: str, branch_id: str) -> Optional[BranchRecord]:
        if self._store is not None:
            item = self._store.get(self._ns(user_id), branch_id)
            if item is None:
                return None
            val = getattr(item, "value", None)
            return BranchRecord(**val) if isinstance(val, dict) else None
        with self._lock:
            val = self._memory.get((user_id or "default_user", branch_id))
            return BranchRecord(**val) if val else None

    def list_for_thread(self, user_id: str, thread_id: str) -> List[BranchRecord]:
        records: List[BranchRecord] = []
        if self._store is not None:
            items = self._store.search(self._ns(user_id))
            for item in items:
                val = getattr(item, "value", None)
                if isinstance(val, dict):
                    rec = BranchRecord(**val)
                    if rec.thread_id == thread_id or rec.origin_thread_id == thread_id:
                        records.append(rec)
        else:
            uid = user_id or "default_user"
            with self._lock:
                for (stored_uid, _), val in self._memory.items():
                    if stored_uid != uid:
                        continue
                    rec = BranchRecord(**val)
                    if rec.thread_id == thread_id or rec.origin_thread_id == thread_id:
                        records.append(rec)
        records.sort(key=lambda r: r.created_at)
        return records


def _extract_msg_role_content(msg: Any) -> Tuple[str, str]:
    if isinstance(msg, dict):
        role = str(msg.get("role") or msg.get("type") or "unknown")
        content = str(msg.get("content") or "")
    else:
        role = str(getattr(msg, "type", "") or getattr(msg, "role", "") or type(msg).__name__)
        raw_content = getattr(msg, "content", "")
        content = raw_content if isinstance(raw_content, str) else str(raw_content)
    return role, content


def _preview(text: str, limit: int = 48) -> str:
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[:limit] + "…"


def sanitize_state_for_branch(values: Dict[str, Any]) -> Dict[str, Any]:
    """深拷贝历史状态用于跨线程分叉，并剥离瞬态写审批/中断键，严禁重放旧写操作。"""
    cleaned: Dict[str, Any] = {}
    for key, val in (values or {}).items():
        if key in TRANSIENT_APPROVAL_KEYS:
            continue
        try:
            cleaned[key] = copy.deepcopy(val)
        except Exception:
            cleaned[key] = val
    return cleaned


def _checkpoint_id_from_config(cfg: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(cfg, dict):
        return None
    val = (cfg.get("configurable") or {}).get("checkpoint_id")
    return str(val) if val else None


def _require_snapshot(agent: Any, thread_id: str, checkpoint_id: Optional[str] = None):
    configurable: Dict[str, Any] = {"thread_id": thread_id}
    if checkpoint_id:
        configurable["checkpoint_id"] = checkpoint_id
    snap = agent.get_state({"configurable": configurable})
    found_id = _checkpoint_id_from_config(getattr(snap, "config", None)) if snap is not None else None
    created_at = getattr(snap, "created_at", None) if snap is not None else None
    metadata = getattr(snap, "metadata", None) if snap is not None else None
    # InMemorySaver 对不存在的 checkpoint_id 会回显空快照（created_at=None 且 metadata=None）
    if not found_id or (not created_at and not metadata):
        raise CheckpointNotFoundError(
            f"Checkpoint not found for thread_id={thread_id!r}, checkpoint_id={checkpoint_id!r}"
        )
    if checkpoint_id and found_id != checkpoint_id:
        raise CheckpointNotFoundError(
            f"Checkpoint mismatch for thread_id={thread_id!r}: requested={checkpoint_id!r}, got={found_id!r}"
        )
    return snap, found_id


class SessionDAGManager:
    """面向 LangGraph Checkpointer 的树状会话与时光倒流分叉管理器。"""

    def __init__(self, store: Optional[Any] = None) -> None:
        self.registry = BranchRegistry(store=store)

    def _snapshot_to_node(self, snapshot: Any, thread_id: str) -> Optional[DAGNode]:
        ckpt_id = _checkpoint_id_from_config(getattr(snapshot, "config", None))
        if not ckpt_id:
            return None
        parent_id = _checkpoint_id_from_config(getattr(snapshot, "parent_config", None))
        meta = getattr(snapshot, "metadata", None) or {}
        values = getattr(snapshot, "values", None) or {}
        messages = list(values.get("messages") or [])
        last_role, last_content = _extract_msg_role_content(messages[-1]) if messages else ("none", "")
        has_interrupt = bool(getattr(snapshot, "interrupts", None))
        return DAGNode(
            checkpoint_id=ckpt_id,
            parent_checkpoint_id=parent_id,
            thread_id=thread_id,
            step=int(meta.get("step", -1)) if isinstance(meta.get("step"), int) else -1,
            source=str(meta.get("source") or "unknown"),
            created_at=str(getattr(snapshot, "created_at", "") or ""),
            message_count=len(messages),
            last_role=last_role,
            last_preview=_preview(last_content),
            has_interrupt=has_interrupt,
        )

    def build_dag(
        self,
        agent: Any,
        thread_id: str,
        *,
        user_id: str = "default_user",
        limit: int = 200,
    ) -> Dict[str, Any]:
        cfg = {"configurable": {"thread_id": thread_id}}
        snapshots = list(agent.get_state_history(cfg, limit=limit))

        nodes_map: Dict[str, DAGNode] = {}
        for snap in snapshots:
            node = self._snapshot_to_node(snap, thread_id)
            if node is not None and node.checkpoint_id not in nodes_map:
                nodes_map[node.checkpoint_id] = node

        edges: List[Dict[str, str]] = []
        roots: List[str] = []
        for cid, node in nodes_map.items():
            pid = node.parent_checkpoint_id
            if pid and pid in nodes_map:
                nodes_map[pid].children_ids.append(cid)
                edges.append({"from": pid, "to": cid})
            else:
                roots.append(cid)

        # 按 step + created_at 稳定排序子节点与根节点
        def _sort_key(cid: str) -> Tuple[int, str, str]:
            n = nodes_map[cid]
            return (n.step, n.created_at, cid)

        roots.sort(key=_sort_key)
        for node in nodes_map.values():
            node.children_ids.sort(key=_sort_key)

        leaves = sorted([cid for cid, n in nodes_map.items() if not n.children_ids], key=_sort_key)
        branch_points = sorted([cid for cid, n in nodes_map.items() if len(n.children_ids) > 1], key=_sort_key)
        for cid in leaves:
            nodes_map[cid].is_leaf = True
        for cid in branch_points:
            nodes_map[cid].is_branch_point = True

        # 挂载已登记的同线程与跨线程分叉标签
        branch_records = self.registry.list_for_thread(user_id, thread_id)
        for rec in branch_records:
            tag = f"{rec.mode}:{rec.label or rec.branch_id[:8]}"
            if rec.origin_thread_id == thread_id and rec.origin_checkpoint_id in nodes_map:
                nodes_map[rec.origin_checkpoint_id].branch_labels.append(f"fork->{tag}")
            if rec.thread_id == thread_id and rec.head_checkpoint_id in nodes_map:
                nodes_map[rec.head_checkpoint_id].branch_labels.append(f"head:{rec.label or rec.branch_id[:8]}")

        dag_dict: Dict[str, Any] = {
            "thread_id": thread_id,
            "node_count": len(nodes_map),
            "nodes": {cid: node.to_dict() for cid, node in nodes_map.items()},
            "edges": edges,
            "roots": roots,
            "leaves": leaves,
            "branch_points": branch_points,
            "branches": [rec.to_dict() for rec in branch_records],
        }
        dag_dict["ascii_tree"] = self.render_ascii_tree(dag_dict)
        return dag_dict

    def render_ascii_tree(self, dag_dict: Dict[str, Any]) -> str:
        nodes = dag_dict.get("nodes") or {}
        roots = dag_dict.get("roots") or []
        if not nodes:
            return f"(empty thread: {dag_dict.get('thread_id')})"

        lines: List[str] = [f"Thread {dag_dict.get('thread_id')} ({len(nodes)} checkpoints)"]

        def _visit(cid: str, prefix: str, is_last: bool) -> None:
            node = nodes[cid]
            connector = "└── " if is_last else "├── "
            markers: List[str] = []
            if node.get("is_branch_point"):
                markers.append("[BRANCH]")
            if node.get("is_leaf"):
                markers.append("[LEAF]")
            if node.get("has_interrupt"):
                markers.append("[INTERRUPT]")
            for lbl in node.get("branch_labels") or []:
                markers.append(f"<{lbl}>")
            marker_str = (" " + " ".join(markers)) if markers else ""
            preview = f" | {node['last_role']}: {node['last_preview']}" if node.get("last_preview") else ""
            short_id = cid[-8:] if len(cid) > 8 else cid
            lines.append(f"{prefix}{connector}s{node['step']} {short_id}{marker_str}{preview}")
            children = node.get("children_ids") or []
            child_prefix = prefix + ("    " if is_last else "│   ")
            for idx, child_id in enumerate(children):
                _visit(child_id, child_prefix, idx == len(children) - 1)

        for idx, root_id in enumerate(roots):
            _visit(root_id, "", idx == len(roots) - 1)
        return "\n".join(lines)

    def fork_checkpoint(
        self,
        agent: Any,
        thread_id: str,
        checkpoint_id: str,
        *,
        label: str = "",
        user_id: str = "default_user",
        next_input: Optional[Dict[str, Any]] = None,
        state_patch: Optional[Dict[str, Any]] = None,
    ) -> BranchRecord:
        """同线程时光倒流分叉：保留原有叶子节点不动，从历史检查点派生新兄弟分支。"""
        _require_snapshot(agent, thread_id, checkpoint_id)
        fork_cfg = {"configurable": {"thread_id": thread_id, "checkpoint_id": checkpoint_id, "user_id": user_id}}

        if next_input is not None:
            agent.invoke(next_input, fork_cfg)
            latest_snap, head_id = _require_snapshot(agent, thread_id)
            _ = latest_snap
        elif state_patch is not None:
            new_cfg = agent.update_state(fork_cfg, state_patch)
            head_id = _checkpoint_id_from_config(new_cfg) or checkpoint_id
        else:
            head_id = checkpoint_id

        record = BranchRecord(
            branch_id=f"br-{uuid.uuid4().hex[:10]}",
            label=label or f"fork@{checkpoint_id[:8]}",
            user_id=user_id,
            thread_id=thread_id,
            origin_thread_id=thread_id,
            origin_checkpoint_id=checkpoint_id,
            head_checkpoint_id=head_id,
            mode="in_thread",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        return self.registry.save(record)

    def fork_to_new_thread(
        self,
        agent: Any,
        source_thread_id: str,
        checkpoint_id: str,
        *,
        label: str = "",
        user_id: str = "default_user",
        new_thread_id: Optional[str] = None,
        next_input: Optional[Dict[str, Any]] = None,
    ) -> BranchRecord:
        """跨线程隔离物化分叉：深拷贝历史状态到新 thread_id 并剥离瞬态审批/中断键。"""
        src_snap, _ = _require_snapshot(agent, source_thread_id, checkpoint_id)
        cloned_values = sanitize_state_for_branch(getattr(src_snap, "values", None) or {})
        target_tid = new_thread_id or f"branch-{uuid.uuid4().hex[:12]}"
        target_cfg = {"configurable": {"thread_id": target_tid, "user_id": user_id}}

        updated_cfg = agent.update_state(target_cfg, cloned_values)
        head_id = _checkpoint_id_from_config(updated_cfg) or ""

        if next_input is not None:
            agent.invoke(next_input, target_cfg)
            _, head_id = _require_snapshot(agent, target_tid)

        if not head_id:
            _, head_id = _require_snapshot(agent, target_tid)

        record = BranchRecord(
            branch_id=f"br-{uuid.uuid4().hex[:10]}",
            label=label or f"iso@{checkpoint_id[:8]}",
            user_id=user_id,
            thread_id=target_tid,
            origin_thread_id=source_thread_id,
            origin_checkpoint_id=checkpoint_id,
            head_checkpoint_id=head_id,
            mode="isolated_thread",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        return self.registry.save(record)

    def compare_branches(
        self,
        agent: Any,
        *,
        thread_a: str,
        thread_b: str,
        ckpt_a: Optional[str] = None,
        ckpt_b: Optional[str] = None,
    ) -> Dict[str, Any]:
        """横向对比两条分支（或同一线程的两个检查点）的公共前缀与分叉差异。"""
        snap_a, id_a = _require_snapshot(agent, thread_a, ckpt_a)
        snap_b, id_b = _require_snapshot(agent, thread_b, ckpt_b)

        msgs_a = [
            {"role": r, "content": c}
            for r, c in (_extract_msg_role_content(m) for m in ((getattr(snap_a, "values", None) or {}).get("messages") or []))
        ]
        msgs_b = [
            {"role": r, "content": c}
            for r, c in (_extract_msg_role_content(m) for m in ((getattr(snap_b, "values", None) or {}).get("messages") or []))
        ]

        shared_len = 0
        for ma, mb in zip(msgs_a, msgs_b):
            if ma == mb:
                shared_len += 1
            else:
                break

        def _last_ai_preview(msgs: Sequence[Dict[str, str]]) -> str:
            for m in reversed(msgs):
                if m["role"] in {"ai", "assistant"}:
                    return _preview(m["content"], limit=120)
            return ""

        return {
            "branch_a": {
                "thread_id": thread_a,
                "checkpoint_id": id_a,
                "message_count": len(msgs_a),
                "has_interrupt": bool(getattr(snap_a, "interrupts", None)),
                "last_ai_preview": _last_ai_preview(msgs_a),
            },
            "branch_b": {
                "thread_id": thread_b,
                "checkpoint_id": id_b,
                "message_count": len(msgs_b),
                "has_interrupt": bool(getattr(snap_b, "interrupts", None)),
                "last_ai_preview": _last_ai_preview(msgs_b),
            },
            "shared_prefix_count": shared_len,
            "shared_prefix_messages": msgs_a[:shared_len],
            "branch_a_unique_messages": msgs_a[shared_len:],
            "branch_b_unique_messages": msgs_b[shared_len:],
        }
