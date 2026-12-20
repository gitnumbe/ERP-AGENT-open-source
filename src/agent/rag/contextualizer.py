"""Contextual Retrieval（上下文增强切片）与文档生命周期/权威度感知。

解决企业知识库中两个经典痛点：
1. 孤立切片丢上下文：长合同/长制度切到第 3~5 段时，原文不再重复标题、生效版本或适用供应商等级；
2. 历史案例/已废止旧制度干扰：免责声明只写在文档开头第 1 行，后续切片脱离上下文后极易在精排里抢占现行正式规范的第 1 名。

本模块在入库阶段为每个切片注入紧凑的文档级上下文前缀（零额外 LLM 成本），并在检索阶段
识别“用户是否在显式查询历史/旧版文档”，以决定是否应用文档权威度先验。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from .models import ChunkRecord, ParsedSection

# 文档权威度状态常量
STATUS_ACTIVE_NORMATIVE = "active_normative"
STATUS_HISTORICAL_CASE = "historical_case"
STATUS_ARCHIVED_OBSOLETE = "archived_obsolete"
STATUS_GENERAL = "general"

_OBSOLETE_MARKERS = (
    "已废止",
    "已替代",
    "正式废止",
    "全面替代",
    "历史归档版",
    "过渡试行版",
    "archived",
    "obsolete",
    "deprecated",
    "transition",
)

_HISTORICAL_CASE_MARKERS = (
    "历史档案",
    "复盘案例集",
    "不构成",
    "历史教训复盘",
    "异常处置记录",
    "archive_scar",
    "case_archive",
)

_NORMATIVE_CATEGORIES = {"policy", "contract", "spec", "sop"}

_HISTORICAL_QUERY_MARKERS = (
    "已废止",
    "旧版",
    "2024",
    "2025",
    "历史案例",
    "复盘案例",
    "案例",
    "以前",
    "过去",
    "曾经",
    "当年",
    "过渡版",
)

_STATUS_LABELS = {
    STATUS_ACTIVE_NORMATIVE: "现行有效正式规范",
    STATUS_HISTORICAL_CASE: "历史故障复盘档案（非现行正式标准）",
    STATUS_ARCHIVED_OBSOLETE: "已废止/已替代旧版制度（仅作历史追溯）",
    STATUS_GENERAL: "一般参考文档",
}

_DEFAULT_AUTHORITY_WEIGHTS = {
    STATUS_ACTIVE_NORMATIVE: 1.0,
    STATUS_GENERAL: 0.95,
    STATUS_HISTORICAL_CASE: 0.78,
    STATUS_ARCHIVED_OBSOLETE: 0.72,
}


@dataclass(frozen=True)
class DocumentContext:
    """文档级结构化上下文摘要（注入至该文档的所有切片）。"""

    title: str
    doc_status: str
    status_label: str
    scope_note: str

    def render_prefix(self) -> str:
        parts = [f"文档: {self.title}", f"状态: {self.status_label}"]
        if self.scope_note:
            parts.append(f"适用说明: {self.scope_note}")
        return "[文档上下文] " + " | ".join(parts)


def _clean_markdown_inline(text: str) -> str:
    cleaned = re.sub(r"^>\s*", "", text.strip())
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def extract_document_context(
    *,
    filename: str,
    category: str,
    description: str,
    sections: Sequence[ParsedSection],
) -> DocumentContext:
    """从文档标题、首段引用说明与文件名中提取文档级上下文与生命周期状态。"""
    title = ""
    preamble_lines: list[str] = []

    if sections:
        first_path = (sections[0].section_path or "").strip()
        if first_path:
            title = first_path.split(" > ")[0].strip()

        # 扫描前两段的前若干行，抽取状态/适用范围说明（如 Markdown `> **适用对象**：...`）
        for sec in sections[:2]:
            for raw_line in sec.content.splitlines()[:6]:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                if stripped.startswith(">") or any(
                    tag in stripped
                    for tag in ("适用对象", "适用范围", "生效日期", "文档状态", "状态说明", "文档性质", "物料大类")
                ):
                    cleaned = _clean_markdown_inline(stripped)
                    if cleaned and cleaned not in preamble_lines:
                        preamble_lines.append(cleaned)
                if len(preamble_lines) >= 2:
                    break
            if len(preamble_lines) >= 2:
                break

    if not title:
        title = description.strip() or filename

    scope_note = "；".join(preamble_lines)
    if len(scope_note) > 150:
        scope_note = scope_note[:147].rstrip("，。；、 ") + "..."

    probe_text = f"{filename}\n{title}\n{description}\n{scope_note}".lower()
    if any(m.lower() in probe_text for m in _OBSOLETE_MARKERS):
        status = STATUS_ARCHIVED_OBSOLETE
    elif any(m.lower() in probe_text for m in _HISTORICAL_CASE_MARKERS):
        status = STATUS_HISTORICAL_CASE
    elif (category or "").strip().lower() in _NORMATIVE_CATEGORIES:
        status = STATUS_ACTIVE_NORMATIVE
    else:
        status = STATUS_GENERAL

    return DocumentContext(
        title=title,
        doc_status=status,
        status_label=_STATUS_LABELS[status],
        scope_note=scope_note,
    )


def enrich_chunks_with_context(
    chunks: Sequence[ChunkRecord],
    doc_context: DocumentContext,
) -> None:
    """原地为文档的所有切片写入上下文前缀与权威度元数据。"""
    prefix = doc_context.render_prefix()
    for chunk in chunks:
        chunk.context_prefix = prefix
        chunk.metadata["doc_status"] = doc_context.doc_status
        chunk.metadata["doc_title"] = doc_context.title
        chunk.metadata["contextual_enriched"] = True


def query_requests_historical_or_archived(query: str) -> bool:
    """判断用户是否显式查询旧版/已废止制度或历史复盘案例。"""
    lowered = (query or "").lower()
    return any(marker in lowered for marker in _HISTORICAL_QUERY_MARKERS)


def authority_multiplier(query: str, chunk: ChunkRecord) -> float:
    """返回文档权威度校准系数。用户显式查旧版/历史案例时不降权，确保旧案追溯准确。"""
    if query_requests_historical_or_archived(query):
        return 1.0
    status = str(chunk.metadata.get("doc_status") or "")
    if not status:
        return 1.0
    return _DEFAULT_AUTHORITY_WEIGHTS.get(status, 1.0)
