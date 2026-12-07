"""Customer-service tools exposed to the agent.

Thin adapters only: business rules live in ``nanobot.customer_service`` so the
REST layer and the eval harness can call the exact same code paths. Every tool
returns JSON so the Model sees structured facts, and so the workbench panels can
render them without a second protocol.

Write tools are idempotent: replaying the same request in the same turn returns
the original record with ``replayed: true`` instead of creating a duplicate.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import contextvars
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from queryweave.agent.tools.base import Tool, ToolResult
from queryweave.customer_service import policy
from queryweave.customer_service.db import session_scope
from queryweave.customer_service.models import IdempotencyKey, Order, Refund, Ticket
from queryweave.customer_service.retrieval import search
from sqlalchemy import or_, select

# Set to an order_no for the duration of a confirmed refund (user click, or
# free-text confirmation against a recorded pending offer); the agent loop
# never sets it itself, so create_refund refuses until the user has confirmed.
_REFUND_CONFIRMATION: contextvars.ContextVar[str] = contextvars.ContextVar(
    "cs_refund_confirmation", default=""
)


@contextmanager
def refund_confirmation(order_no: str):
    """解锁指定订单的退款门禁（仅 workflow 可调用；点击与文字确认共用）。"""
    token = _REFUND_CONFIRMATION.set((order_no or "").strip().upper())
    try:
        yield
    finally:
        _REFUND_CONFIRMATION.reset(token)


# 漏发/少发/缺发/错发是商家责任，工单统一归 quality（高优先级）。
_MERCHANT_FAULT_RE = re.compile(r"漏发|少发|缺发|错发|发错|寄错|漏装|少件")
_TICKET_CATEGORIES = {"refund", "logistics", "quality", "invoice", "price", "complaint", "other"}


def _normalize_ticket(category: str, summary: str, priority: str) -> tuple[str, str]:
    """工单类别与优先级归一：摘要含商家责任关键词时强制 quality/high。"""
    if _MERCHANT_FAULT_RE.search(summary or ""):
        category = "quality"
    if category not in _TICKET_CATEGORIES:
        category = "other"
    if priority not in {"normal", "high", "urgent"}:
        priority = "normal"
    if category == "quality" and priority == "normal":
        priority = "high"
    return category, priority


def _dump(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


def _ownership_checked(tool, order, kwargs: dict) -> bool:
    """订单级归属校验（P0 越权防护）。

    运行时把令牌解析出的 customer_id 经 `_customer_id` 注入工具参数
    （覆盖模型可能伪造的同名字段）；订单不属于该客户时统一按「未找到」
    返回——不泄露订单存在性与任何内容。
    """
    customer_id = str(kwargs.get("_customer_id") or "").strip()
    if not customer_id:
        return True  # 无身份上下文（评测/离线）不在此判定，由入口层兜底
    return bool(order is not None and order.customer_id == customer_id)


def _deny_other_order(tool):
    return tool.error(_dump({
        "found": False,
        "message": "未找到对应订单，请核对订单号。",
    }))


def _idempotency_key(scope: str, *parts: str) -> str:
    digest = hashlib.sha1("|".join((scope, *parts)).encode("utf-8")).hexdigest()
    return f"{scope}:{digest}"


def _order_payload(order: Order, *, days: int | None = None) -> dict:
    return {
        "order_no": order.order_no,
        "customer_id": order.customer_id,
        "customer_name": order.customer_name,
        "product_name": order.product_name,
        "sku": order.sku,
        "quantity": order.quantity,
        "amount_cents": order.amount_cents,
        "amount_yuan": round(order.amount_cents / 100, 2),
        "status": order.status,
        "channel": order.channel,
        "address": order.address,
        "created_at": order.created_at,
        "paid_at": order.paid_at,
        "shipped_at": order.shipped_at,
        "delivered_at": order.delivered_at,
        "days_since_delivery": days,
    }


def find_order(session, *, order_no: str = "", phone: str = "") -> Order | None:
    statement = select(Order)
    filters = []
    if (order_no or "").strip():
        filters.append(Order.order_no == order_no.strip().upper())
    if (phone or "").strip():
        filters.append(Order.customer_phone == phone.strip())
    if not filters:
        return None
    return session.scalar(statement.where(or_(*filters)).order_by(Order.created_at.desc()))


class QueryOrderTool(Tool):
    @property
    def name(self) -> str:
        return "query_order"

    @property
    def description(self) -> str:
        return (
            "按订单号或下单手机号查询订单详情（商品、金额、状态、签收时间）。"
            "客户提到订单号或手机号时优先调用。"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "order_no": {"type": "string", "description": "订单号，例如 WA10000001"},
                "phone": {"type": "string", "description": "下单手机号，11 位"},
            },
            "anyOf": [{"required": ["order_no"]}, {"required": ["phone"]}],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, **kwargs: Any) -> Any:
        order_no = str(kwargs.get("order_no") or "")
        phone = str(kwargs.get("phone") or "")
        with session_scope() as session:
            order = find_order(session, order_no=order_no, phone=phone)
            if order is None:
                return self.error(_dump({
                    "found": False,
                    "message": "未找到对应订单，请核对订单号或下单手机号。",
                }))
            if not _ownership_checked(self, order, kwargs):
                # 他人订单（含用他人手机号查询）：与「未找到」同话术，不泄露存在性。
                return _deny_other_order(self)
            days = policy.days_since_delivery(order.delivered_at)
            return _dump({"found": True, "order": _order_payload(order, days=days)})


class ListCustomerOrdersTool(Tool):
    @property
    def name(self) -> str:
        return "list_customer_orders"

    @property
    def description(self) -> str:
        return (
            "按客户维度列出最近的订单（订单号、商品、状态、金额、签收天数），不需要订单号。"
            "客户说『我的订单/我的快递』但没给订单号时先调用本工具，用返回的候选订单继续处理；"
            "只有一单就直接按那一单回答，多单则列出候选让客户确认，不要反问订单号。"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string", "description": "客户 ID，例如 C1002"},
                "phone": {"type": "string", "description": "下单手机号，11 位"},
                "limit": {"type": "integer", "description": "返回条数，默认 5"},
            },
            "anyOf": [{"required": ["customer_id"]}, {"required": ["phone"]}],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, **kwargs: Any) -> Any:
        from queryweave.customer_service import customers

        customer_id = str(kwargs.get("customer_id") or "")
        phone = str(kwargs.get("phone") or "")
        limit = int(kwargs.get("limit") or 5)
        identity = customers.resolve_identity(customer_id=customer_id, phone=phone)
        if identity is None:
            return self.error(_dump({
                "found": False,
                "message": "没有查到该客户，请客户提供下单手机号或订单号。",
            }))
        orders = customers.recent_orders(
            customer_id=identity.customer_id, phone=identity.phone, limit=limit,
        )
        if not orders:
            return self.error(_dump({
                "found": False,
                "customer": identity.as_dict(),
                "message": "该客户名下暂无订单。",
            }))
        return _dump({
            "found": True,
            "customer": identity.as_dict(),
            "count": len(orders),
            "orders": orders,
            "note": "多单时请让客户确认是哪一单（给订单号+商品），不要反问订单号。",
        })


class CustomerProfileTool(Tool):
    @property
    def name(self) -> str:
        return "customer_profile"

    @property
    def description(self) -> str:
        return (
            "会话开始时加载客户档案：姓名、手机号、全部订单（状态/金额/签收天数）、"
            "进行中的退款、未结工单，以及需要现在处理的事项（可退/超期/在途/待发货）。"
            "客服应在客户开口前调用本工具，之后不要反问客户身份或订单号。"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string", "description": "客户 ID，例如 C1002"},
                "phone": {"type": "string", "description": "下单手机号，11 位"},
            },
            "anyOf": [{"required": ["customer_id"]}, {"required": ["phone"]}],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, **kwargs: Any) -> Any:
        from queryweave.customer_service import customers

        profile = customers.customer_profile(
            customer_id=str(kwargs.get("customer_id") or ""),
            phone=str(kwargs.get("phone") or ""),
        )
        if not profile.get("known"):
            return self.error(_dump({
                "found": False,
                "message": "没有查到该客户，请客户提供下单手机号。",
            }))
        return _dump({"found": True, **profile})


class QueryLogisticsTool(Tool):
    @property
    def name(self) -> str:
        return "query_logistics"

    @property
    def description(self) -> str:
        return "查询订单的物流轨迹与最新节点。用于回答『到哪了』『为什么不动了』类问题。"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"order_no": {"type": "string", "description": "订单号"}},
            "required": ["order_no"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, **kwargs: Any) -> Any:
        from queryweave.customer_service import contracts
        from queryweave.customer_service.models import LogisticsEvent

        order_no = str(kwargs.get("order_no") or "").strip().upper()
        with session_scope() as session:
            order = session.scalar(select(Order).where(Order.order_no == order_no))
            if order is None:
                return self.error(_dump({"found": False, "message": "订单不存在。"}))
            if not _ownership_checked(self, order, kwargs):
                return _deny_other_order(self)
            rows = session.scalars(
                select(LogisticsEvent).where(LogisticsEvent.order_no == order_no)
            ).all()
            # 外部事件契约：去重、丢未来事件、乱序检测、水位线、签收兜底。
            normalized = contracts.normalize_events(
                rows, order_no=order_no, order_status=str(order.status or ""),
                delivered_at=order.delivered_at,
            )
            stale_hours = normalized["stale_hours"]
            sla = contracts.sla_profile(address=str(order.address or ""))
            rules = contracts.rules()
            risks: list[dict] = []
            if order.status == "paid" and order.paid_at is not None:
                paid_hours = int(
                    (contracts.now_utc() - contracts._aware(order.paid_at)).total_seconds() / 3600
                )
                promise = int(rules["ship_promise_hours"])
                if paid_hours >= promise:
                    risks.append({
                        "code": "ship_overdue", "label": "疑似漏发",
                        "message": f"已付款 {paid_hours} 小时仍未发货（承诺 {promise} 小时内发货）。建议先安抚客户并创建物流催查工单。",
                        **contracts.fact("", source="computed",
                                         evidence=f"paid_at + {paid_hours}h > {promise}h",
                                         conditional=False, actionable=True),
                    })
                else:
                    risks.append({
                        "code": "not_shipped_yet", "label": "待发货",
                        "message": f"已付款 {paid_hours} 小时，仍在 {promise} 小时发货承诺期内。",
                        **contracts.fact("", source="computed", evidence="paid_at",
                                         conditional=False, actionable=True),
                    })
            if stale_hours is not None and order.status == "shipped":
                if stale_hours >= int(sla["lost_hours"]):
                    # 条件性承诺：确认丢件才成立，且必须先走查件状态机。
                    risks.append({
                        "code": "possibly_lost", "label": "疑似丢件",
                        "message": (
                            f"已 {stale_hours} 小时无物流更新（阈值 {sla['lost_hours']} 小时，"
                            f"{sla['profile']} 线路）。仅凭轨迹不能认定丢件：请先发起查件，"
                            "等承运商回复确认；确认丢件后才可安排补发或全额退款，"
                            "确认丢件的全额退款按政策另补偿 10 元无门槛券。"
                        ),
                        **contracts.fact("", source="computed+policy",
                                         evidence=f"watermark + {stale_hours}h; P-SHIPPING-DELAY",
                                         conditional=True, actionable=False),
                    })
                elif stale_hours >= int(sla["stuck_hours"]):
                    risks.append({
                        "code": "logistics_stuck", "label": "物流停滞",
                        "message": f"已 {stale_hours} 小时无物流更新（阈值 {sla['stuck_hours']} 小时）。可发起物流催查工单。",
                        **contracts.fact("", source="computed",
                                         evidence=f"watermark + {stale_hours}h",
                                         conditional=False, actionable=True),
                    })
            if order.status == "delivered" and order.delivered_at is not None:
                days = contracts.biz_day_diff(contracts.now_utc(), order.delivered_at)
                if days <= int(rules["quality_window_days"]):
                    risks.append({
                        "code": "receipt_check", "label": "签收核验",
                        "message": f"签收 {days} 天。若客户反馈缺发、少发、错发，属商家责任：补发/换货运费由商家承担，可走质量工单。",
                        **contracts.fact("", source="computed+policy",
                                         evidence="delivered_at in biz tz",
                                         conditional=True, actionable=False),
                    })
            return _dump({
                "found": True,
                "order_no": order_no,
                "status": order.status,
                "latest": normalized["latest"],
                "stale_hours": stale_hours,
                "risks": risks,
                "events": normalized["events"],
                "diagnostics": normalized["diagnostics"],
                "sla": sla,
                "source": normalized["source"],
                "facts": [
                    contracts.fact(f"stale_hours={stale_hours}", source="computed",
                                   evidence="watermark(event_time) - now", conditional=False),
                    contracts.fact(f"order_status={order.status}", source="db",
                                   evidence="cs_orders.status", conditional=False),
                ],
            })


class SearchKnowledgeTool(Tool):
    @property
    def name(self) -> str:
        return "search_knowledge"

    @property
    def description(self) -> str:
        return (
            "检索客服知识库（退换货政策、退款时效、物流规则、发票、保修等）。"
            "回答政策类问题前必须调用，并在回答中引用命中的 doc_id。"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索语句，尽量包含业务关键词"},
                "category": {
                    "type": "string",
                    "description": "可选分类：refund / quality / logistics / order / invoice / escalation / faq / biz（企业文档）；政策问题建议留空以检索全部",
                },
                "top_k": {"type": "integer", "description": "返回条数，默认 5"},
            },
            "required": ["query"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, **kwargs: Any) -> Any:
        query = str(kwargs.get("query") or "").strip()
        if not query:
            return self.error(_dump({"message": "query 不能为空。"}))
        category = str(kwargs.get("category") or "").strip() or None
        top_k = int(kwargs.get("top_k") or 5)
        result = search(query, top_k=max(1, min(top_k, 10)), category=category)
        return _dump({
            "found": bool(result.hits),
            "query": query,
            "hits": [hit.as_dict() for hit in result.hits],
        })


class CheckReturnEligibilityTool(Tool):
    @property
    def name(self) -> str:
        return "check_return_eligibility"

    @property
    def description(self) -> str:
        return (
            "依据退换货政策判定某订单能否退货/退款/换货，返回是否可办、依据的政策编号与原因。"
            "不要自行判断时效，必须调用本工具。"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "order_no": {"type": "string", "description": "订单号"},
                "reason": {
                    "type": "string",
                    "description": "退货原因：no_reason（无理由）/ quality（质量问题）",
                },
            },
            "required": ["order_no"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, **kwargs: Any) -> Any:
        order_no = str(kwargs.get("order_no") or "").strip().upper()
        reason = str(kwargs.get("reason") or "no_reason")
        with session_scope() as session:
            order = session.scalar(select(Order).where(Order.order_no == order_no))
            if order is None:
                return self.error(_dump({"found": False, "message": "订单不存在。"}))
            if not _ownership_checked(self, order, kwargs):
                return _deny_other_order(self)
            decision = policy.evaluate_return(order, reason=reason)
            return _dump({
                "found": True,
                "order_no": order_no,
                "amount_yuan": round((order.amount_cents or 0) / 100, 2),
                "decision": decision.as_dict(),
            })


class CreateRefundTool(Tool):
    @property
    def name(self) -> str:
        return "create_refund"

    @property
    def description(self) -> str:
        return "为符合条件的订单发起退款（幂等：按订单号去重，换退款原因重复调用也不会重复退款）。"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "order_no": {"type": "string", "description": "订单号"},
                "reason": {"type": "string", "description": "退款原因"},
                "amount_cents": {"type": "integer", "description": "退款金额（分），不传则全额"},
            },
            "required": ["order_no"],
        }

    async def execute(self, **kwargs: Any) -> Any:
        order_no = str(kwargs.get("order_no") or "").strip().upper()
        reason = str(kwargs.get("reason") or "no_reason").strip()
        with session_scope() as session:
            # FOR UPDATE 锁订单行：并发两个退款请求在此串行化，第二个必须等
            # 第一个提交后才能读到新状态，从根源堵住“双退”竞态。
            order = session.scalar(
                select(Order).where(Order.order_no == order_no).with_for_update()
            )
            if order is None:
                return self.error(_dump({"ok": False, "message": "订单不存在。"}))

            # Safety gate: a refund is a money movement, so it never fires on the
            # agent's own judgement. The user must confirm (a click sets the token);
            # until then the tool returns "needs confirmation" and the agent asks.
            if _REFUND_CONFIRMATION.get() != order_no:
                return self.error(_dump({
                    "ok": False,
                    "needs_confirmation": True,
                    "order_no": order_no,
                    "amount_yuan": round((order.amount_cents or 0) / 100, 2),
                    "message": (
                        "退款需要用户明确确认。请先用 check_return_eligibility 确认符合条件，"
                        "向用户说明退款金额，并请求明确确认（例如点击「确认退款」）。"
                        "在用户确认前，不要重复调用本工具。"
                    ),
                }))

            decision = policy.evaluate_return(order, reason=reason)
            if not decision.allowed:
                return self.error(_dump({
                    "ok": False,
                    "message": decision.message,
                    "decision": decision.as_dict(),
                }))

            # 同一订单已有退款单时绝不重复划款：写前直接查退款记录兜底。
            existing_refund = session.scalar(
                select(Refund).where(Refund.order_no == order_no).limit(1)
            )
            if existing_refund is not None:
                return self.error(_dump({
                    "ok": False,
                    "duplicate": True,
                    "refund_no": existing_refund.refund_no,
                    "message": f"该订单已有退款单 {existing_refund.refund_no}，无需重复发起。",
                }))

            amount = int(kwargs.get("amount_cents") or order.amount_cents)
            # 幂等键只取 (order_no)：换 reason、换措辞都是同一笔钱，
            # 键里带 reason 就给了“改个理由再退一次”留后门。
            key = _idempotency_key("refund", order_no)
            existing = session.get(IdempotencyKey, key)
            if existing is not None:
                return _dump({**existing.result, "replayed": True})

            refund_no = f"RF{datetime.now(UTC):%Y%m%d%H%M%S}{secrets.randbelow(900) + 100}"
            session.add(Refund(
                refund_no=refund_no,
                order_no=order_no,
                amount_cents=amount,
                reason=reason,
                status="accepted",
                idempotency_key=key,
            ))
            order.status = "refunding"
            payload = {
                "ok": True,
                "replayed": False,
                "refund_no": refund_no,
                "order_no": order_no,
                "amount_cents": amount,
                "amount_yuan": round(amount / 100, 2),
                "status": "accepted",
                "message": decision.message,
                "policy_ids": decision.policy_ids,
                "eta": "审核通过后 1-3 个工作日原路退回",
            }
            session.add(IdempotencyKey(key=key, scope="refund", result=payload))
            return _dump(payload)


class CreateTicketTool(Tool):
    @property
    def name(self) -> str:
        return "create_ticket"

    @property
    def description(self) -> str:
        return (
            "创建售后工单并转交专员处理（幂等）。适用于超出权限、金额较大、"
            "资金核查、二次投诉、客户明确要求专员的场景。"
            "漏发/缺发/错发等商家责任问题传 category=quality。"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "order_no": {"type": "string", "description": "关联订单号，可为空"},
                "category": {
                    "type": "string",
                    "description": "工单类型：refund / logistics / quality / invoice / price / complaint / other",
                },
                "summary": {"type": "string", "description": "问题摘要，包含客户诉求与已确认事实"},
                "priority": {"type": "string", "description": "normal / high / urgent"},
            },
            "required": ["category", "summary"],
        }

    async def execute(self, **kwargs: Any) -> Any:
        order_no = str(kwargs.get("order_no") or "").strip().upper()
        category = str(kwargs.get("category") or "other").strip()
        summary = str(kwargs.get("summary") or "").strip()
        priority = str(kwargs.get("priority") or "normal").strip()
        if not summary:
            return self.error(_dump({"ok": False, "message": "summary 不能为空。"}))

        # 类别归一：漏发/少发/缺发/错发是商家责任，统一归 quality 且至少
        # high 优先级（依据 P-RETURN-FREIGHT：此类运费由商家承担）。
        category, priority = _normalize_ticket(category, summary, priority)

        key = _idempotency_key("ticket", order_no, category, summary[:120])
        with session_scope() as session:
            existing = session.get(IdempotencyKey, key)
            if existing is not None:
                return _dump({**existing.result, "replayed": True})

            ticket_no = f"TK{datetime.now(UTC):%Y%m%d%H%M%S}{secrets.randbelow(900) + 100}"
            session.add(Ticket(
                ticket_no=ticket_no,
                order_no=order_no,
                category=category,
                summary=summary,
                priority=priority,
                status="open",
                idempotency_key=key,
                # P1-2 工单回写：记录建单会话，回写结果据此唤醒原对话。
                session_id=str(kwargs.get("session_id") or ""),
            ))
            payload = {
                "ok": True,
                "replayed": False,
                "ticket_no": ticket_no,
                "order_no": order_no,
                "category": category,
                "priority": priority,
                "status": "open",
                "message": "工单已创建，专员将在 2 小时内首次响应，24 小时内给出处理结论。",
            }
            session.add(IdempotencyKey(key=key, scope="ticket", result=payload))
            return _dump(payload)


class InstantRefundTool(Tool):
    """待发货极速退款：取消发货 + 全额原路退回（幂等，无需人工审批）。

    Business rule: goods never left the warehouse, so there is no return,
    no inspection, and no money-risk review. Approval is actively wrong here.
    """

    @property
    def name(self) -> str:
        return "instant_refund"

    @property
    def description(self) -> str:
        return "待发货（未发货）订单极速全额退款：取消发货并原路退回，无需退货与人工审批。"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "order_no": {"type": "string", "description": "待发货订单号"},
                "reason": {"type": "string", "description": "退款原因"},
            },
            "required": ["order_no"],
        }

    async def execute(self, **kwargs: Any) -> Any:
        order_no = str(kwargs.get("order_no") or "").strip().upper()
        reason = str(kwargs.get("reason") or "unshipped_cancel").strip()
        with session_scope() as session:
            # 同 create_refund：行锁串行化并发请求，堵双退竞态。
            order = session.scalar(
                select(Order).where(Order.order_no == order_no).with_for_update()
            )
            if order is None:
                return self.error(_dump({"ok": False, "message": "订单不存在。"}))
            if order.status not in {"paid", "pending"}:
                return self.error(_dump({
                    "ok": False,
                    "message": f"订单状态 {order.status} 不是待发货，不能走极速退款。",
                }))
            key = _idempotency_key("instant_refund", order_no)
            existing = session.get(IdempotencyKey, key)
            if existing is not None:
                return _dump({**existing.result, "replayed": True})
            existing_refund = session.scalar(select(Refund).where(Refund.order_no == order_no))
            if existing_refund is not None:
                return self.error(_dump({"ok": False, "message": "该订单已有退款记录。"}))
            amount = int(order.amount_cents or 0)
            refund_no = f"RF{datetime.now(UTC):%Y%m%d%H%M%S}{secrets.randbelow(900) + 100}"
            session.add(Refund(
                refund_no=refund_no,
                order_no=order_no,
                amount_cents=amount,
                reason=reason,
                status="completed",
                idempotency_key=key,
            ))
            order.status = "refunded"
            payload = {
                "ok": True,
                "replayed": False,
                "instant": True,
                "refund_no": refund_no,
                "order_no": order_no,
                "amount_cents": amount,
                "amount_yuan": round(amount / 100, 2),
                "status": "completed",
                "message": "订单未发货，已取消发货并全额原路退款。",
            }
            session.add(IdempotencyKey(key=key, scope="refund", result=payload))
            return _dump(payload)


class ChangeAddressTool(Tool):
    """改址写工具：只允许待发货/运输中订单，幂等键防重复执行。"""

    @property
    def name(self) -> str:
        return "change_address"

    @property
    def description(self) -> str:
        return "修改订单收货地址（仅限待发货/已发货订单，需人工审批后由确定性流程调用）。"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "order_no": {"type": "string", "description": "订单号"},
                "new_address": {"type": "string", "description": "完整新地址（省市区+详细地址+收件人+电话）"},
            },
            "required": ["order_no", "new_address"],
        }

    async def execute(self, **kwargs: Any) -> Any:
        order_no = str(kwargs.get("order_no") or "").strip().upper()
        new_address = str(kwargs.get("new_address") or "").strip()
        if not new_address or len(new_address) < 8:
            return self.error(_dump({"ok": False, "message": "新地址不完整。"}))
        key = _idempotency_key("address", order_no, new_address[:120])
        with session_scope() as session:
            existing = session.get(IdempotencyKey, key)
            if existing is not None:
                return _dump({**existing.result, "replayed": True})
            order = session.scalar(select(Order).where(Order.order_no == order_no))
            if order is None:
                return self.error(_dump({"ok": False, "message": "订单不存在。"}))
            if order.status not in {"paid", "shipped"}:
                return self.error(_dump({
                    "ok": False,
                    "message": f"当前状态 {order.status} 不支持改址，已签收/已完成订单需走拒收或重下单流程。",
                }))
            old = order.address
            order.address = new_address
            payload = {
                "ok": True, "replayed": False, "order_no": order_no,
                "old_address": old, "new_address": new_address,
                "message": "收货地址已更新，跨省运费差额以承运商核算为准。",
            }
            session.add(IdempotencyKey(key=key, scope="address", result=payload))
            return _dump(payload)


class ListFlowsTool(Tool):
    """查询运行时 playbook：流程场景、条件、步骤、审批与公开数据依据。

    The agent never owns the process definition; it can only read it here.
    """

    @property
    def name(self) -> str:
        return "list_flows"

    @property
    def description(self) -> str:
        return (
            "查询确定性流程目录（由公开工单数据集与 ITIL 规范生成）："
            "每个场景的触发条件、步骤、是否需要人工审批及依据。"
            "客户问流程/审批/时效时调用，不要凭常识回答。"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["refund", "address_change", "ticket"],
                    "description": "只看某类流程；留空返回全部",
                },
            },
            "required": [],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, **kwargs: Any) -> Any:
        from queryweave.customer_service import playbook

        kind = str(kwargs.get("kind") or "").strip()
        catalog = playbook.catalog()
        if kind:
            catalog = [item for item in catalog if item["kind"] == kind]
        return _dump({
            "ok": True,
            "source": "public playbook",
            "sources": playbook.load()["sources"],
            "scenarios": catalog,
        })


class StartFlowTool(Tool):
    """Agent 只负责发起确定性流程；写操作由流程引擎按步骤执行，不自由发挥。"""

    @property
    def name(self) -> str:
        return "start_flow"

    @property
    def description(self) -> str:
        return (
            "启动确定性售后流程（退款/改址/建工单/漏发缺发补发）。模型只能发起，"
            "不能自己执行写操作；流程会按固定步骤核验、审批、执行并留下审计记录。"
            "退款需先获得用户明确确认；补发（resend）用于漏发/缺发/错发的商家责任处理。"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["refund", "address_change", "ticket", "resend"],
                    "description": "流程类型；漏发/缺发/错发补发用 resend",
                },
                "order_no": {"type": "string", "description": "订单号"},
                "reason": {"type": "string", "description": "退款原因或问题摘要"},
                "new_address": {"type": "string", "description": "改址流程必填：完整新地址"},
                "category": {"type": "string", "description": "工单类别：refund/logistics/quality/invoice/price/complaint/other；漏发/缺发/错发用 quality"},
            },
            "required": ["kind"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, **kwargs: Any) -> Any:
        # 由 agent_loop 拦截并交给 flows 引擎；此处仅返回请求体，绝不写库。
        return _dump({"ok": True, "request": kwargs})


class QueryTicketTool(Tool):
    @property
    def name(self) -> str:
        return "query_ticket"

    @property
    def description(self) -> str:
        return "按工单号或订单号查询工单状态。"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "ticket_no": {"type": "string", "description": "工单号"},
                "order_no": {"type": "string", "description": "订单号"},
            },
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, **kwargs: Any) -> Any:
        ticket_no = str(kwargs.get("ticket_no") or "").strip().upper()
        order_no = str(kwargs.get("order_no") or "").strip().upper()
        with session_scope() as session:
            statement = select(Ticket)
            if ticket_no:
                statement = statement.where(Ticket.ticket_no == ticket_no)
            elif order_no:
                statement = statement.where(Ticket.order_no == order_no)
            else:
                return self.error(_dump({"ok": False, "message": "请提供工单号或订单号。"}))
            tickets = session.scalars(statement.order_by(Ticket.created_at.desc()).limit(5)).all()
            return _dump({
                "found": bool(tickets),
                "tickets": [
                    {
                        "ticket_no": item.ticket_no,
                        "order_no": item.order_no,
                        "category": item.category,
                        "summary": item.summary,
                        "priority": item.priority,
                        "status": item.status,
                        "created_at": item.created_at,
                    }
                    for item in tickets
                ],
            })


__all__ = [
    "ListCustomerOrdersTool",
    "QueryOrderTool",
    "QueryLogisticsTool",
    "SearchKnowledgeTool",
    "CheckReturnEligibilityTool",
    "CreateRefundTool",
    "CreateTicketTool",
    "QueryTicketTool",
    "ChangeAddressTool",
    "InstantRefundTool",
    "StartFlowTool",
    "ListFlowsTool",
    "UpdatePlanTool",
    "current_plan",
    "refund_confirmation",
]


# Planning module state: the agent's declared plan for the current turn. The
# model owns it (update_plan), the runtime only records and surfaces it.
_CURRENT_PLAN: contextvars.ContextVar[dict] = contextvars.ContextVar(
    "cs_current_plan", default={}
)


def current_plan() -> dict:
    return dict(_CURRENT_PLAN.get() or {})


class UpdatePlanTool(Tool):
    """规划模块：模型显式声明/更新多步骤任务的执行计划。

    The plan is data, not prose: steps + a cursor, so the workbench can render
    progress and the trace can replay what the agent intended to do.
    """

    @property
    def name(self) -> str:
        return "update_plan"

    @property
    def description(self) -> str:
        return (
            "规划模块：记录或更新当前任务的执行计划。处理多步骤任务（如退款流程："
            "查订单 → 核验资格 → 客户确认 → 执行退款）时调用；完成某步后更新 current。"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "计划步骤列表（最多 8 步），每步一句话",
                },
                "current": {
                    "type": "integer",
                    "description": "当前进行到的步骤序号（从 1 开始；0 表示尚未开始）",
                },
            },
            "required": ["steps"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, **kwargs: Any) -> Any:
        raw_steps = kwargs.get("steps")
        if not isinstance(raw_steps, list):
            return self.error(_dump({"ok": False, "message": "steps 必须是字符串数组。"}))
        steps = [str(item).strip()[:80] for item in raw_steps if str(item).strip()][:8]
        if not steps:
            return self.error(_dump({"ok": False, "message": "计划至少需要一步。"}))
        try:
            current = int(kwargs.get("current") or 0)
        except (TypeError, ValueError):
            current = 0
        plan = {
            "steps": steps,
            "current": max(0, min(current, len(steps))),
            "total": len(steps),
            "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        _CURRENT_PLAN.set(plan)
        return _dump({"ok": True, "plan": plan})


class QueryInvestigationTool(Tool):
    """只读：查件单状态。确认丢件之前不得给资金承诺。"""

    @property
    def name(self) -> str:
        return "query_investigation"

    @property
    def description(self) -> str:
        return "查询某订单的物流查件单状态：是否等承运商回复、是否已确认丢件、后续可办什么。"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"order_no": {"type": "string", "description": "订单号"}},
            "required": ["order_no"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, **kwargs: Any) -> Any:
        from queryweave.customer_service import fulfillment

        order_no = str(kwargs.get("order_no") or "").strip().upper()
        with session_scope() as session:
            order = session.scalar(select(Order).where(Order.order_no == order_no))
            if order is not None and not _ownership_checked(self, order, kwargs):
                return _deny_other_order(self)
        case = fulfillment.get_case(order_no=order_no)
        return _dump({
            "found": case is not None,
            "order_no": order_no,
            "case": case,
            "message": "承运商确认丢件后，才能安排补发或退款。" if case and not case["confirmed"]
                       else ("已确认丢件，可安排补发或退款。" if case else "尚无查件单。"),
        })


class OpenInvestigationTool(Tool):
    """疑似丢件的唯一合法出口：只登记查件，不动资金。"""

    @property
    def name(self) -> str:
        return "open_investigation"

    @property
    def description(self) -> str:
        return (
            "物流疑似丢件时发起查件单（幂等、不产生资金动作）。"
            "只有已发货订单且轨迹停滞超过配置阈值时才可发起；"
            "承运商确认丢件前，不要承诺补发、退款或补偿。"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "order_no": {"type": "string", "description": "订单号"},
                "reason": {"type": "string", "description": "查件原因摘要"},
                "session_id": {"type": "string", "description": "会话 ID，可为空"},
            },
            "required": ["order_no"],
        }

    async def execute(self, **kwargs: Any) -> Any:
        from queryweave.customer_service import contracts, fulfillment
        from queryweave.customer_service.models import LogisticsEvent

        order_no = str(kwargs.get("order_no") or "").strip().upper()
        with session_scope() as session:
            order = session.scalar(select(Order).where(Order.order_no == order_no))
            if order is None:
                return self.error(_dump({"ok": False, "message": "订单不存在。"}))
            if not _ownership_checked(self, order, kwargs):
                return _deny_other_order(self)
            if str(order.status) != "shipped":
                return self.error(_dump({
                    "ok": False,
                    "message": f"订单状态 {order.status} 不属于已发货在途，无需发起丢件查件。",
                }))
            rows = session.scalars(
                select(LogisticsEvent).where(LogisticsEvent.order_no == order_no)
            ).all()
            normalized = contracts.normalize_events(
                rows, order_no=order_no, order_status="shipped",
                delivered_at=order.delivered_at,
            )
            stale = normalized["stale_hours"] or 0
            threshold = int(contracts.sla_profile(address=str(order.address or ""))["lost_hours"])
            if stale < threshold:
                return self.error(_dump({
                    "ok": False,
                    "message": f"轨迹停滞 {stale} 小时，未达查件阈值 {threshold} 小时；请先发起物流催查。",
                }))
        result = fulfillment.open_case(
            order_no, session_id=str(kwargs.get("session_id") or ""),
            reason=str(kwargs.get("reason") or "轨迹长时间无更新，疑似丢件"),
        )
        return _dump(result)


class TransferHumanTool(Tool):
    """转人工：体验型接管（takeover）与事务型转接（escalate）。

    由 agent_loop 拦截执行——转接包（摘要 / 已做操作 / 承诺 / 信号）只有
    runtime 组装得出来，模型只提供 reason、mode 与处理建议。
    """

    @property
    def name(self) -> str:
        return "transfer_human"

    @property
    def description(self) -> str:
        return (
            "转人工。两种场景：mode=takeover——客户强烈不满、同一问题反复多轮、"
            "或客户明确要求人工，主动接管并推送沟通记录给坐席；mode=escalate——"
            "超出你权限的事（如需工程师排查的故障、超出审批权限的特殊退款），"
            "转给对应团队并挂起等待处理结果。转接后会带上下文，请告知客户无需重复描述。"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "reason": {"type": "string", "description": "转人工原因一句话（会进转接包摘要）"},
                "mode": {"type": "string", "enum": ["takeover", "escalate"],
                          "description": "takeover=客户不满主动接管；escalate=权限外事务转对应团队"},
                "suggestion": {"type": "string", "description": "给坐席的处理建议（已查到的事实、建议方案）"},
            },
            "required": ["reason"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, **kwargs: Any) -> Any:
        # 由 agent_loop 拦截并交给 escalation 模块；此处仅返回请求体，绝不落单。
        return _dump({"ok": True, "request": kwargs})


def _selftest() -> None:  # pragma: no cover - manual smoke helper
    from queryweave.customer_service.seed import seed

    seed()
    from queryweave.customer_service.db import session_scope as scope

    with scope() as session:
        order = session.scalar(select(Order).where(Order.order_no == "WA10000001"))
        assert order is not None
        print("order:", order.order_no, order.status)
    assert ToolResult.error("x").is_error
