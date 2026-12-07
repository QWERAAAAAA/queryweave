"""业务单据端点：工单回写、转人工闭环、查件状态机、履约与对账。"""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import select

from queryweave.customer_service import escalation, fulfillment
from queryweave.customer_service.db import session_scope
from queryweave.customer_service.models import (
    Fulfillment as FulfillmentRow,
    Order,
    Ticket,
    TicketUpdate,
)

from ..schemas import (
    CarrierReplyRequest,
    CaseResolveRequest,
    HandoffResolveRequest,
    InvestigationOpenRequest,
    WritebackRequest,
)
from ..security import require_admin, require_auth, require_resource_owner

router = APIRouter(tags=["tickets"])


@router.post("/v1/tickets/{ticket_no}/writeback")
def ticket_writeback(ticket_no: str, payload: WritebackRequest, request: Request) -> dict:
    """专员侧回写工单结果；下一轮对话自动注入回执唤醒原会话。"""
    require_resource_owner(request, ticket_no=ticket_no)
    with session_scope() as session:
        ticket = session.scalar(select(Ticket).where(Ticket.ticket_no == ticket_no))
        if ticket is None:
            raise HTTPException(status_code=404, detail=f"ticket {ticket_no} not found")
        ticket.status = payload.status
        if payload.status in {"resolved", "closed"} and ticket.resolved_at is None:
            ticket.resolved_at = datetime.now(UTC)
        session.add(TicketUpdate(
            ticket_no=ticket_no,
            order_no=ticket.order_no or "",
            status=payload.status,
            note=payload.note,
            injected=False,
        ))
        return {
            "ok": True,
            "ticket_no": ticket_no,
            "status": payload.status,
            "note": payload.note,
            "session_id": ticket.session_id or "",
            "message": "回执已记录；客户下次来话时将自动收到处理结果。",
        }


@router.get("/v1/handoffs")
def handoff_list(status: str = "", limit: int = 50, request: Request = None) -> dict:
    require_admin(request)
    return {
        "handoffs": escalation.list_handoffs(status=status, limit=limit),
        "stats": escalation.stats(),
    }


@router.post("/v1/handoffs/{handoff_no}/resolve")
def handoff_resolve(
    handoff_no: str, payload: HandoffResolveRequest, request: Request
) -> dict:
    require_resource_owner(request, handoff_no=handoff_no)
    result = escalation.resolve_handoff(
        handoff_no,
        resolution=payload.resolution,
        note=payload.note,
        assignee=payload.assignee,
    )
    if result.get("reused"):
        return {**result, "message": "该转接单已处理过，本次为重复回写，未再次生效。"}
    if not result.get("ok"):
        raise HTTPException(status_code=404, detail=result.get("message", "handoff not found"))
    return {**result, "message": "回写已记录；客户下次来话时将自动收到处理结果。"}


# ---------- 查件状态机：疑似丢件 → 承运商确认 → 资金动作 ----------
@router.post("/v1/logistics/investigations")
def investigation_open(payload: InvestigationOpenRequest, request: Request) -> dict:
    require_resource_owner(request, order_no=payload.order_no)
    return fulfillment.open_case(
        payload.order_no, session_id=payload.session_id, reason=payload.reason
    )


@router.get("/v1/logistics/investigations")
def investigation_get(request: Request, order_no: str = "") -> dict:
    require_resource_owner(request, order_no=order_no)
    return {"order_no": order_no, "case": fulfillment.get_case(order_no=order_no)}


@router.post("/v1/logistics/investigations/{case_no}/carrier-reply")
def investigation_reply(
    case_no: str, payload: CarrierReplyRequest, request: Request
) -> dict:
    # 承运商回执属于内部集成动作：管理员令牌（或 DEV_MODE 登录态）。
    require_admin(request)
    return fulfillment.carrier_reply(case_no, payload.outcome, payload.note)


@router.post("/v1/logistics/investigations/{case_no}/resolve")
def investigation_resolve(
    case_no: str, payload: CaseResolveRequest, request: Request
) -> dict:
    require_resource_owner(request, case_no=case_no)
    return fulfillment.resolve_case(case_no, payload.resolution, payload.amount_cents)


# ---------- 履约单据、重试与对账 ----------
@router.get("/v1/fulfillments")
def fulfillment_list(request: Request, order_no: str = "") -> dict:
    identity = require_auth(request)
    with session_scope() as session:
        statement = select(FulfillmentRow).order_by(FulfillmentRow.created_at.desc()).limit(200)
        if order_no:
            require_resource_owner(request, order_no=order_no)
            statement = statement.where(FulfillmentRow.order_no == order_no.upper())
        else:
            # 不传订单号只返回本人订单的履约单，避免全量列表泄露他人交易。
            own_numbers = session.scalars(
                select(Order.order_no).where(Order.customer_id == identity["customer_id"])
            ).all()
            statement = statement.where(FulfillmentRow.order_no.in_(own_numbers or [""]))
        rows = session.scalars(statement).all()
        return {"fulfillments": [
            {
                "fulfillment_no": row.fulfillment_no,
                "order_no": row.order_no,
                "kind": row.kind,
                "status": row.status,
                "external_ref": row.external_ref,
                "attempts": row.attempts,
                "last_error": row.last_error,
                "case_no": row.case_no,
                "reconciled": row.reconciled,
            }
            for row in rows
        ]}


@router.post("/v1/fulfillments/{fulfillment_no}/retry")
def fulfillment_retry(fulfillment_no: str, request: Request) -> dict:
    require_resource_owner(request, fulfillment_no=fulfillment_no)
    return fulfillment.retry(fulfillment_no)


@router.post("/v1/fulfillments/{fulfillment_no}/reconcile")
def fulfillment_reconcile_one(fulfillment_no: str, request: Request) -> dict:
    require_resource_owner(request, fulfillment_no=fulfillment_no)
    return fulfillment.mark_reconciled(fulfillment_no)


@router.get("/v1/reconciliation/report")
def reconciliation_report(request: Request) -> dict:
    require_admin(request)
    return fulfillment.reconcile()
