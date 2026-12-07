"""转人工闭环：Agent 负责「什么时候转、转什么」，坐席侧只 resolve，结果回流。

两类触发（见 PLATFORM_DESIGN.md 第 4 节）：

- **takeover（体验型）**：客户强不满、同一问题重复多轮、显式要求人工 —— 主动
  接管。转接包带案件摘要、已做操作、承诺台账、客户信号与建议方案，坐席不用
  让客户对着空白窗口重讲一遍。
- **escalate（事务型）**：Agent 权限外的事（超权限的特殊退款、需要工程师排查
  的故障）——下发工单或审批的同时挂起会话（checkpoint 保留），处理完 resolve
  回写，下一轮注入结果继续聊。

本模块不做坐席工作台：坐席侧只需要列表（``list_handoffs``）与 resolve。
"""

from __future__ import annotations

import secrets
from datetime import UTC, datetime

from sqlalchemy import select

from .db import init_schema, session_scope
from .models import Handoff


def _no() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    return f"HO{stamp}{secrets.token_hex(3).upper()}"


def _brief(row: Handoff) -> dict:
    return {
        "handoff_no": row.handoff_no,
        "session_id": row.session_id,
        "customer_id": row.customer_id,
        "order_no": row.order_no,
        "mode": row.mode,
        "status": row.status,
        "reason": row.reason,
        "summary": row.summary,
        "actions": row.actions or [],
        "commitments": row.commitments or [],
        "signals": row.signals or {},
        "suggestion": row.suggestion,
        "resolution": row.resolution,
        "note": row.note,
        "assignee": row.assignee,
        "created_at": row.created_at.isoformat() if row.created_at else "",
        "resolved_at": row.resolved_at.isoformat() if row.resolved_at else "",
    }


def build_package(
    *,
    session_id: str = "",
    order_no: str = "",
    summary: str = "",
    actions: list | None = None,
    commitments: list | None = None,
    signals: dict | None = None,
    suggestion: str = "",
) -> dict:
    """组装转接包：转「什么」——坐席拿到即可接手，客户无需重讲。"""
    return {
        "summary": (summary or "").strip()[:500],
        "order_no": (order_no or "").strip().upper(),
        "actions": list(actions or [])[:10],
        "commitments": list(commitments or [])[:10],
        "signals": dict(signals or {}),
        "suggestion": (suggestion or "").strip()[:500],
        "session_id": session_id,
    }


def open_handoff(
    *,
    session_id: str,
    customer_id: str = "",
    order_no: str = "",
    mode: str = "takeover",
    reason: str = "",
    package: dict | None = None,
) -> dict:
    """创建转接单。幂等：同会话同 mode 已有 open 单据时直接复用，不开第二张。"""
    mode = mode if mode in {"takeover", "escalate"} else "takeover"
    package = package or {}
    init_schema()
    with session_scope() as session:
        existing = session.scalar(
            select(Handoff).where(
                Handoff.session_id == session_id,
                Handoff.mode == mode,
                Handoff.status == "open",
            )
        )
        if existing is not None:
            return {"ok": True, "reused": True, **_brief(existing)}
        row = Handoff(
            handoff_no=_no(),
            session_id=session_id,
            customer_id=(customer_id or "").strip(),
            order_no=(package.get("order_no") or order_no or "").strip().upper(),
            mode=mode,
            status="open",
            reason=(reason or "").strip()[:300],
            summary=str(package.get("summary") or ""),
            actions=package.get("actions") or [],
            commitments=package.get("commitments") or [],
            signals=package.get("signals") or {},
            suggestion=str(package.get("suggestion") or ""),
        )
        session.add(row)
        session.flush()
        return {"ok": True, "reused": False, **_brief(row)}


def resolve_handoff(handoff_no: str, *, resolution: str, note: str = "", assignee: str = "") -> dict:
    """坐席/专员处理完回写结果；结果挂起，客户下次来话时注入原会话。"""
    resolution = (resolution or "").strip()
    if not resolution:
        return {"ok": False, "message": "resolution 不能为空。"}
    init_schema()
    with session_scope() as session:
        row = session.scalar(select(Handoff).where(Handoff.handoff_no == handoff_no.strip()))
        if row is None:
            return {"ok": False, "message": f"转接单 {handoff_no} 不存在。"}
        if row.status == "resolved":
            return {"ok": False, "reused": True, "message": "该转接单已处理过，不要重复回写。"}
        row.status = "resolved"
        row.resolution = resolution[:500]
        row.note = (note or "").strip()[:1000]
        row.assignee = (assignee or "").strip()[:64]
        row.resolved_at = datetime.now(UTC)
        return {"ok": True, "handoff_no": row.handoff_no, "session_id": row.session_id}


def pending_handoff_results(session_id: str) -> list[dict]:
    """取出本会话名下已处理但未注入的转接结果（消费即清，只唤醒一次）。"""
    if not (session_id or "").strip():
        return []
    init_schema()
    with session_scope() as session:
        rows = session.scalars(
            select(Handoff)
            .where(
                Handoff.session_id == session_id,
                Handoff.status == "resolved",
                Handoff.injected.is_(False),
            )
            .order_by(Handoff.resolved_at.desc())
        ).all()
        results = [
            {
                "handoff_no": row.handoff_no,
                "mode": row.mode,
                "reason": row.reason,
                "resolution": row.resolution,
                "note": row.note,
                "assignee": row.assignee,
            }
            for row in rows
        ]
        for row in rows:
            row.injected = True
        return results


def open_for_session(session_id: str) -> dict | None:
    """本会话当前挂起的转接单（存在时提示 Agent「人工处理中」防重复办理）。"""
    if not (session_id or "").strip():
        return None
    init_schema()
    with session_scope() as session:
        row = session.scalar(
            select(Handoff).where(
                Handoff.session_id == session_id, Handoff.status == "open"
            )
        )
        return _brief(row) if row is not None else None


def list_handoffs(*, status: str = "", limit: int = 50) -> list[dict]:
    init_schema()
    with session_scope() as session:
        statement = select(Handoff).order_by(Handoff.created_at.desc()).limit(max(1, min(limit, 200)))
        if status in {"open", "resolved"}:
            statement = statement.where(Handoff.status == status)
        rows = session.scalars(statement).all()
        return [_brief(row) for row in rows]


def stats() -> dict:
    init_schema()
    with session_scope() as session:
        total = len(session.scalars(select(Handoff.handoff_no)).all())
        open_rows = session.scalars(
            select(Handoff.handoff_no).where(Handoff.status == "open")
        ).all()
        takeover = session.scalars(
            select(Handoff.handoff_no).where(Handoff.mode == "takeover")
        ).all()
        escalate = session.scalars(
            select(Handoff.handoff_no).where(Handoff.mode == "escalate")
        ).all()
    return {
        "total": total,
        "open": len(open_rows),
        "takeover": len(takeover),
        "escalate": len(escalate),
    }
