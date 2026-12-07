"""Bad Case 回流端点：自动候选、人工确认、状态流转、回归集输出。"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import select

from queryweave.customer_service.db import session_scope
from queryweave.customer_service.models import AgentTrace, BadCase

from .. import badcases as svc
from ..schemas import BadCaseRequest, BadCaseStatusRequest
from ..security import require_admin

router = APIRouter(tags=["badcases"])


@router.post("/v1/bad-cases")
def bad_case_create(payload: BadCaseRequest, request: Request) -> dict:
    require_admin(request)
    with session_scope() as session:
        row = session.scalar(select(AgentTrace).where(AgentTrace.trace_id == payload.trace_id))
        if row is None:
            raise HTTPException(status_code=404, detail=f"trace {payload.trace_id} not found")
        bad, created = svc.upsert(
            session, row,
            reason=payload.reason, note=payload.note,
            source=payload.source or "manual", assertions=payload.assertions or None,
        )
        return {"ok": True, "created": created, "bad_case": svc.as_dict(bad)}


@router.post("/v1/bad-cases/auto-detect")
def bad_case_auto_detect(request: Request, limit: int = 50) -> dict:
    """从 judge/guard/错误信号自动生成候选；不转金标，仍需人工确认。"""
    require_admin(request)
    created = 0
    candidates: list[dict] = []
    with session_scope() as session:
        rows = session.scalars(
            select(AgentTrace).order_by(AgentTrace.created_at.desc()).limit(max(1, min(limit, 200)))
        ).all()
        for trace in rows:
            signal = svc.trace_signal(trace)
            if signal == "manual":
                continue
            bad, is_new = svc.upsert(
                session, trace,
                reason=f"auto:{signal}",
                note="结构化信号自动候选，待人工确认",
                source="auto",
            )
            created += int(is_new)
            if is_new:
                candidates.append(svc.as_dict(bad))
    return {"ok": True, "scanned": len(rows), "created": created, "candidates": candidates}


@router.get("/v1/bad-cases")
def bad_case_list(request: Request, limit: int = 50, status: str = "") -> dict:
    require_admin(request)
    with session_scope() as session:
        statement = select(BadCase)
        if status:
            statement = statement.where(BadCase.status == status)
        rows = session.scalars(
            statement.order_by(BadCase.created_at.desc()).limit(max(1, min(limit, 200)))
        ).all()
        return {"bad_cases": [svc.as_dict(row) for row in rows]}


@router.post("/v1/bad-cases/{case_id}/gold")
def bad_case_to_gold(case_id: int, request: Request) -> dict:
    """人工确认：候选 → confirmed，进入回归集。"""
    require_admin(request)
    with session_scope() as session:
        row = session.get(BadCase, case_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"bad case {case_id} not found")
        if row.status not in {"candidate", "regression_failed"}:
            raise HTTPException(status_code=409, detail=f"状态 {row.status} 不能转金标")
        row.gold_converted = True
        row.status = "confirmed"
        return {"ok": True, "gold_case": svc.as_gold_case(row)}


@router.post("/v1/bad-cases/{case_id}/status")
def bad_case_status(case_id: int, payload: BadCaseStatusRequest, request: Request) -> dict:
    """状态流转：confirmed → fixed → 回归结果，非法跃迁拒绝。"""
    require_admin(request)
    with session_scope() as session:
        row = session.get(BadCase, case_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"bad case {case_id} not found")
        if payload.status not in svc.TRANSITIONS.get(row.status, set()):
            raise HTTPException(
                status_code=409,
                detail=f"非法状态跃迁：{row.status} → {payload.status}",
            )
        row.status = payload.status
        if payload.fix_version:
            row.fix_version = payload.fix_version
        if payload.note:
            row.note = f"{row.note}\n{payload.note}".strip()[:2000]
        return {"ok": True, "bad_case": svc.as_dict(row)}


@router.get("/v1/eval/bad-cases")
def bad_case_gold_set(request: Request, limit: int = 100) -> dict:
    """回归金标集：只输出已确认且未关闭的用例，供 runner / CI 直接消费。"""
    require_admin(request)
    with session_scope() as session:
        rows = session.scalars(
            select(BadCase)
            .where(
                BadCase.gold_converted.is_(True),
                BadCase.status.in_(svc.REGRESSION_STATUSES),
            )
            .order_by(BadCase.created_at.desc())
            .limit(max(1, min(limit, 500)))
        ).all()
        return {"cases": [svc.as_gold_case(row) for row in rows], "total": len(rows)}
