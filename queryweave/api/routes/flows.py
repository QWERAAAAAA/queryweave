"""确定性流程端点：目录、查询、人工审批与中断。

审批是唯一允许在一轮对话之外改变业务状态的写路径。
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from queryweave.customer_service import commitments, flows, playbook
from queryweave.customer_service.db import session_scope
from queryweave.customer_service.models import Commitment

from ..schemas import ApprovalRequest, CancelRequest
from ..security import require_resource_owner, require_write_scope

router = APIRouter(tags=["flows"])


@router.get("/v1/flows")
def flow_list(session_id: str = "") -> dict:
    return {"flows": flows.for_session(session_id) if session_id else []}


@router.get("/v1/flows/catalog")
def flow_catalog() -> dict:
    """流程目录：条件 / 步骤 / 是否审批 / 业务理由，供评测直接核对。"""
    return {
        "scenarios": flows.catalog(),
        "sources": flows.sources(),
        "state_machine": playbook.load()["state_machine"],
    }


@router.get("/v1/flows/{run_id}")
def flow_detail(run_id: str) -> dict:
    state = flows.get(run_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"flow {run_id} not found")
    return state


@router.post("/v1/flows/{run_id}/approve")
async def flow_approve(run_id: str, payload: ApprovalRequest, request: Request) -> dict:
    require_resource_owner(request, run_id=run_id)
    result = await flows.approve(run_id, payload.approver)
    return {"run_id": run_id, **result}


@router.post("/v1/flows/{run_id}/cancel")
def flow_cancel(run_id: str, payload: CancelRequest, request: Request) -> dict:
    require_resource_owner(request, run_id=run_id)
    result = flows.cancel(run_id, payload.reason)
    return {"run_id": run_id, **result}


@router.get("/v1/commitments")
def commitment_list(
    request: Request, customer_id: str = "", session_id: str = ""
) -> dict:
    """名下有效承诺 + 台账体检（open / expired / 过期率）。"""
    from sqlalchemy import select

    require_write_scope(request, customer_id=customer_id)
    rows = []
    if customer_id:
        rows = commitments.open_for(customer_id=customer_id)
    elif session_id:
        with session_scope() as session:
            rows_raw = session.scalars(
                select(Commitment).where(
                    Commitment.session_id == session_id, Commitment.status == "open"
                ).order_by(Commitment.created_at.desc())
            ).all()
            rows = [
                {
                    "commitment_no": row.commitment_no,
                    "order_no": row.order_no,
                    "kind": row.kind,
                    "text": row.text,
                    "deadline": row.deadline.isoformat() if row.deadline else "",
                    "status": row.status,
                }
                for row in rows_raw
            ]
    return {"commitments": rows, "stats": commitments.stats()}
