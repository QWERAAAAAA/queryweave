"""鉴权与资源归属校验。

三层边界：
1. ``require_auth`` —— 所有客服请求都要有效令牌，身份以令牌为准；
2. ``require_admin`` —— 内部集成动作与全局运维视图仅管理员可用；
3. ``require_resource_owner`` —— 单据/流程/会话必须属于令牌客户（防 IDOR）。

不区分“资源不存在”与“无权限”，统一 403，避免探测资源存在性。
"""

from __future__ import annotations

import hmac
import os

from fastapi import HTTPException, Request
from sqlalchemy import select

from queryweave.customer_service import auth, customers
from queryweave.customer_service.db import session_scope
from queryweave.customer_service.models import (
    FlowRun,
    Fulfillment,
    Handoff,
    LogisticsInvestigation,
    SessionMemory,
    Ticket,
)


def require_auth(request: Request) -> dict:
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    identity = auth.resolve(token)
    if identity is None:
        raise HTTPException(status_code=401, detail="未登录或登录已过期，请先完成手机号验证。")
    return identity


def require_write_scope(request: Request, *, customer_id: str = "") -> dict:
    """写端点与按客户查询端点：身份必须与请求中的 customer_id 一致。"""
    identity = require_auth(request)
    if customer_id and customer_id.strip() != identity["customer_id"]:
        raise HTTPException(status_code=403, detail="无权访问其他客户的数据。")
    return identity


def require_admin(request: Request) -> dict:
    """管理员令牌优先；DEV_MODE 下允许已登录客户，生产必须显式配置令牌。"""
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    expected = os.environ.get("NANOBOT_CS_ADMIN_TOKEN", "").strip()
    if expected and hmac.compare_digest(token, expected):
        return {"mode": "admin-token", "customer_id": "", "phone": ""}
    if auth.DEV_MODE:
        return {**require_auth(request), "mode": "dev-authenticated"}
    raise HTTPException(status_code=403, detail="需要管理员令牌。")


def _session_owned(session_id: str, customer_id: str) -> bool:
    if not session_id or not customer_id:
        return False
    with session_scope() as db:
        row = db.get(SessionMemory, session_id)
        return bool(row is not None and row.customer_id == customer_id)


def require_resource_owner(
    request: Request,
    *,
    order_no: str = "",
    ticket_no: str = "",
    handoff_no: str = "",
    case_no: str = "",
    run_id: str = "",
    fulfillment_no: str = "",
    session_id: str = "",
) -> dict:
    """资源级归属校验：先按资源号反查订单，再校验是否属于令牌客户。"""
    identity = require_auth(request)
    customer_id = identity["customer_id"]
    target_order = (order_no or "").strip().upper()

    with session_scope() as db:
        if not target_order and ticket_no:
            row = db.scalar(select(Ticket).where(Ticket.ticket_no == ticket_no))
            if row is None:
                raise HTTPException(status_code=403, detail="无权访问该资源。")
            target_order = str(row.order_no or "")
            session_id = session_id or row.session_id
        if not target_order and case_no:
            row = db.scalar(
                select(LogisticsInvestigation).where(LogisticsInvestigation.case_no == case_no)
            )
            if row is None:
                raise HTTPException(status_code=403, detail="无权访问该资源。")
            target_order = str(row.order_no or "")
            session_id = session_id or row.session_id
        if not target_order and run_id:
            row = db.scalar(select(FlowRun).where(FlowRun.run_id == run_id))
            if row is None:
                raise HTTPException(status_code=403, detail="无权访问该资源。")
            target_order = str(row.order_no or "")
            session_id = session_id or row.session_id
        if not target_order and fulfillment_no:
            row = db.scalar(
                select(Fulfillment).where(Fulfillment.fulfillment_no == fulfillment_no)
            )
            if row is None:
                raise HTTPException(status_code=403, detail="无权访问该资源。")
            target_order = str(row.order_no or "")
            session_id = session_id or ""
        if not target_order and handoff_no:
            row = db.scalar(select(Handoff).where(Handoff.handoff_no == handoff_no))
            if row is None:
                raise HTTPException(status_code=403, detail="无权访问该资源。")
            if row.customer_id:
                if row.customer_id != customer_id:
                    raise HTTPException(status_code=403, detail="无权访问该资源。")
                return identity
            session_id = session_id or row.session_id
            target_order = str(row.order_no or "")

    if target_order:
        if not customers.order_owned(target_order, customer_id):
            raise HTTPException(status_code=403, detail="无权访问该资源。")
        return identity
    if session_id and _session_owned(session_id, customer_id):
        return identity
    raise HTTPException(status_code=403, detail="无权访问该资源。")
