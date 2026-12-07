"""对话端点：按客户身份打开会话、同步/流式发起一轮对话。"""

from __future__ import annotations

from fastapi import APIRouter, Request
from sse_starlette.sse import EventSourceResponse

from queryweave.customer_service import customers
from queryweave.customer_service.leases import session_lease
from queryweave.customer_service.workflow import handle_turn
from queryweave.customer_service.workflow import open_session as open_desk

from ..schemas import OpenRequest, TurnRequest
from ..security import require_auth
from ..sse import event_source, session_lock

router = APIRouter(tags=["chat"])


@router.get("/v1/customers")
def list_customers(request: Request) -> list[dict]:
    """登录后只返回本人账号；客服终端仍可用其它工具查全量数据。"""
    identity = require_auth(request)
    return [
        row for row in customers.list_customers()
        if row.get("customer_id") == identity["customer_id"]
    ]


@router.post("/v1/chat/open")
async def open_case(payload: OpenRequest, request: Request) -> dict:
    """Load the account before the customer types: orders, refunds, buttons."""
    identity = require_auth(request)
    result = await open_desk(
        session_id=payload.session_id,
        customer_id=identity["customer_id"],
        phone=identity["phone"],
        chat_id=payload.chat_id,
    )
    return result.as_dict()


@router.post("/v1/chat/open/stream")
async def stream_open(payload: OpenRequest, request: Request) -> EventSourceResponse:
    identity = require_auth(request)

    async def run_open(sink):
        result = await open_desk(
            session_id=payload.session_id,
            customer_id=identity["customer_id"],
            phone=identity["phone"],
            chat_id=payload.chat_id,
            on_event=sink,
        )
        return result.as_dict()

    return event_source(run_open)


@router.post("/v1/chat/turns")
async def create_turn(payload: TurnRequest, request: Request) -> dict:
    identity = require_auth(request)
    # 会话单飞：并发请求排队，不交错读写同一份会话记忆。
    async with session_lease(payload.session_id):
        result = await handle_turn(
            payload.message,
            session_id=payload.session_id,
            chat_id=payload.chat_id,
            customer_id=identity["customer_id"],
            phone=identity["phone"],
            choice=payload.choice,
            ablations=payload.ablations,
        )
    return {**result.as_dict(), "request_id": payload.request_id}


@router.post("/v1/chat/turns/stream")
async def stream_turn(payload: TurnRequest, request: Request) -> EventSourceResponse:
    identity = require_auth(request)

    async def run_turn(sink):
        async with session_lease(payload.session_id):
            result = await handle_turn(
                payload.message,
                session_id=payload.session_id,
                chat_id=payload.chat_id,
                customer_id=identity["customer_id"],
                phone=identity["phone"],
                choice=payload.choice,
                ablations=payload.ablations,
                on_event=sink,
            )
        return {**result.as_dict(), "request_id": payload.request_id}

    return event_source(run_turn)
