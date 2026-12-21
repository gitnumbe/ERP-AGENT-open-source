"""会话 DAG 树状分支 API（Pi-Agent /tree 对等能力）。"""
from __future__ import annotations

from typing import Any, Awaitable, Callable, Literal, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from ...agent.session_dag import CheckpointNotFoundError, SessionDAGManager

router = APIRouter(prefix="/api/sessions", tags=["session-dag"])

ResolverFn = Callable[[str], Awaitable[Tuple[Any, SessionDAGManager]]]
_custom_resolver: Optional[ResolverFn] = None


def set_dag_runtime_resolver(resolver: Optional[ResolverFn]) -> None:
    """注入自定义 (agent, SessionDAGManager) 解析器，便于离线测试免 Mongo/Docker。"""
    global _custom_resolver
    _custom_resolver = resolver


async def _resolve_runtime(user_id: str) -> Tuple[Any, SessionDAGManager]:
    if _custom_resolver is not None:
        return await _custom_resolver(user_id)
    from ..agent_loader import agent_loader

    session = await agent_loader.get_session(user_id)
    return session.agent, SessionDAGManager(store=agent_loader.store)


class ForkSessionRequest(BaseModel):
    checkpoint_id: str
    label: str = ""
    user_id: str = "default_user"
    mode: Literal["isolated_thread", "in_thread"] = "isolated_thread"
    prompt: Optional[str] = None
    new_thread_id: Optional[str] = None


# 注意：静态路径 /compare 必须注册在参数路径 /{thread_id}/tree 之前
@router.get("/compare")
async def compare_session_branches(
    thread_a: str = Query(...),
    thread_b: str = Query(...),
    ckpt_a: Optional[str] = Query(default=None),
    ckpt_b: Optional[str] = Query(default=None),
    user_id: str = Query(default="default_user"),
):
    """横向对比两条分支（或同一线程的两个检查点）的公共前缀与分叉差异。"""
    agent, manager = await _resolve_runtime(user_id)
    try:
        return manager.compare_branches(
            agent,
            thread_a=thread_a,
            thread_b=thread_b,
            ckpt_a=ckpt_a,
            ckpt_b=ckpt_b,
        )
    except CheckpointNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{thread_id}/tree")
async def get_session_tree(
    thread_id: str,
    user_id: str = Query(default="default_user"),
    limit: int = Query(default=200, ge=1, le=1000),
):
    """获取指定会话的 Checkpointer DAG 树结构与可读 ASCII 树。"""
    agent, manager = await _resolve_runtime(user_id)
    return manager.build_dag(agent, thread_id, user_id=user_id, limit=limit)


@router.post("/{thread_id}/fork")
async def fork_session(thread_id: str, body: ForkSessionRequest):
    """从指定历史检查点分叉出平行分支（支持同线程时光倒流或跨线程隔离物化）。"""
    agent, manager = await _resolve_runtime(body.user_id)
    next_input = {"messages": [HumanMessage(content=body.prompt)]} if body.prompt else None
    try:
        if body.mode == "in_thread":
            record = manager.fork_checkpoint(
                agent,
                thread_id,
                body.checkpoint_id,
                label=body.label,
                user_id=body.user_id,
                next_input=next_input,
            )
        else:
            record = manager.fork_to_new_thread(
                agent,
                thread_id,
                body.checkpoint_id,
                label=body.label,
                user_id=body.user_id,
                new_thread_id=body.new_thread_id,
                next_input=next_input,
            )
    except CheckpointNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"branch": record.to_dict()}
