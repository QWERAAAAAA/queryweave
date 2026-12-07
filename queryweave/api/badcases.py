"""Bad Case 回流领域服务：候选检测、去重、结构化断言与状态流转。"""

from __future__ import annotations

import hashlib

from sqlalchemy import select

from queryweave.customer_service.models import AgentTrace, BadCase

# 状态机：只有进入回归集的用例才参与防复发断言。
TRANSITIONS = {
    "candidate": {"confirmed", "closed"},
    "confirmed": {"fixed", "closed"},
    "fixed": {"regression_passed", "regression_failed", "closed"},
    "regression_failed": {"fixed", "closed"},
    "regression_passed": {"closed"},
    "closed": set(),
}
REGRESSION_STATUSES = {"confirmed", "fixed", "regression_passed", "regression_failed"}


def fingerprint(text: str, intent: str) -> str:
    normalized = "".join((text or "").lower().split()) + "|" + (intent or "")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def trace_signal(trace: AgentTrace) -> str:
    """从已有结构信号给候选一个可审计的成因标签。"""
    if str(trace.answer or "").startswith("ERROR"):
        return "llm_error"
    if (trace.decision or {}).get("fact_guard"):
        return "fact_guard"
    if not trace.grounded and trace.answer:
        return "ungrounded"
    return "manual"


def derive_assertions(trace: AgentTrace, explicit: dict | None = None) -> dict:
    """断言从 trace 自动派生，人工可覆盖；不把 reason 原文当 contains。"""
    base = {
        "tools": [
            str(item.get("name") or "")
            for item in (trace.tools or [])
            if isinstance(item, dict) and item.get("name")
        ],
        "evidence": [
            str(item.get("doc_id") or "")
            for item in (trace.retrieval or [])
            if isinstance(item, dict)
            and str(item.get("doc_id") or "").startswith(("P-", "FAQ-"))
        ],
        "contains": [],
        "forbidden": [],
        "expect_ticket": False,
        "grounded": True,
    }
    for key in ("tools", "evidence", "contains", "forbidden", "expect_ticket", "grounded"):
        if explicit and key in explicit:
            base[key] = explicit[key]
    return base


def as_dict(row: BadCase) -> dict:
    return {
        "id": row.id,
        "trace_id": row.trace_id,
        "session_id": row.session_id,
        "user_input": row.user_input,
        "answer": row.answer,
        "intent": row.intent,
        "reason": row.reason,
        "note": row.note,
        "gold_converted": row.gold_converted,
        "status": row.status,
        "source": row.source,
        "fix_version": row.fix_version,
        "assertions": row.assertions or {},
        "regression": row.regression or {},
        "created_at": row.created_at.isoformat() if row.created_at else "",
        "updated_at": row.updated_at.isoformat() if row.updated_at else "",
    }


def as_gold_case(row: BadCase) -> dict:
    """投影成 GoldenCase 格式：结构化断言驱动回归。"""
    a = row.assertions or {}
    return {
        "id": f"BC{row.id:03d}",
        "category": "bad_case_regression",
        "message": row.user_input,
        "intent": row.intent,
        "tools": list(a.get("tools") or []),
        "evidence": list(a.get("evidence") or []),
        "contains": list(a.get("contains") or []),
        "forbidden": list(a.get("forbidden") or []),
        "expect_ticket": bool(a.get("expect_ticket") or False),
    }


def upsert(
    session,
    trace: AgentTrace,
    *,
    reason: str,
    note: str,
    source: str,
    assertions: dict | None = None,
) -> tuple[BadCase, bool]:
    """同输入+意图去重：重复标注只更新原因，不重复沉淀用例。"""
    fp = fingerprint(trace.user_input, trace.intent)
    existing = session.scalar(select(BadCase).where(BadCase.fingerprint == fp))
    if existing is not None:
        existing.reason = reason or existing.reason
        existing.note = note or existing.note
        return existing, False
    bad = BadCase(
        trace_id=trace.trace_id,
        session_id=trace.session_id,
        user_input=trace.user_input or "",
        answer=trace.answer or "",
        intent=trace.intent or "",
        reason=reason,
        note=note,
        source=source,
        fingerprint=fp,
        status="candidate",
        assertions=derive_assertions(trace, assertions),
    )
    session.add(bad)
    session.flush()
    return bad, True
