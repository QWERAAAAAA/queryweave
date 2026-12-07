"""Who is on the other side of the conversation.

Support traffic is identity-first: the customer says "我的快递到哪了" and expects
the agent to already know which parcel they mean. Two pieces of state make that
work without interrogating them every turn:

- the identity bound to a session (customer id or phone), and
- the shortlist of recent orders offered last time, so a follow-up like
  "第二个" or "那个耳机" resolves instead of restarting the question.

Everything here is best effort. A missing row, a stale session or an empty
result must degrade to "ask a targeted question", never fail the turn — hence
the swallowed errors in the memory helpers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from sqlalchemy import func, select

from . import commitments
from .db import init_schema, session_scope
from .models import CustomerFact, Order, Refund, SessionMemory, Ticket, TicketUpdate
from .policy import days_since_delivery

PHONE_RE = re.compile(r"^1[3-9]\d{9}$")
ORDER_NO_RE = re.compile(r"\b(WA\d{8})\b", re.IGNORECASE)

_DIGITS = {str(n): n for n in range(1, 10)}
_HAN = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_ORDINAL_RE = re.compile(r"第?\s*([1-9一二两三四五六七八九])\s*(?:个|单|条|笔)?")

_SCHEMA_READY = False


def _ensure_schema() -> None:
    """``create_all`` is idempotent; do it once per process on first use."""
    global _SCHEMA_READY
    if _SCHEMA_READY:
        return
    init_schema()
    _SCHEMA_READY = True


def looks_like_phone(value: str) -> bool:
    return bool(PHONE_RE.match((value or "").strip()))


@dataclass
class Identity:
    customer_id: str = ""
    customer_name: str = ""
    phone: str = ""

    @property
    def known(self) -> bool:
        return bool(self.customer_id or self.phone)

    def as_dict(self) -> dict:
        return {
            "customer_id": self.customer_id,
            "customer_name": self.customer_name,
            "phone": mask_phone(self.phone),
        }


def mask_phone(phone: str) -> str:
    phone = (phone or "").strip()
    return f"{phone[:3]}****{phone[-4:]}" if len(phone) >= 7 else phone


def resolve_identity(*, customer_id: str = "", phone: str = "") -> Identity | None:
    """Look up who is asking, accepting an id or a phone in either argument.

    A phone may map to more than one customer record (shared family number), so
    the phone stays the key and orders are grouped by it.
    """
    customer_id = (customer_id or "").strip()
    phone = (phone or "").strip()
    if looks_like_phone(customer_id) and not phone:
        phone, customer_id = customer_id, ""
    if not customer_id and not phone:
        return None

    _ensure_schema()
    with session_scope() as session:
        statement = select(Order)
        statement = statement.where(
            Order.customer_id == customer_id if customer_id else Order.customer_phone == phone
        )
        order = session.scalar(statement.order_by(Order.created_at.desc()))
        if order is None:
            return None
        if customer_id:
            return Identity(order.customer_id, order.customer_name, order.customer_phone)
        return Identity(customer_id="", customer_name=order.customer_name, phone=phone)


def order_owned(order_no: str, customer_id: str, session=None) -> bool:
    """订单级归属校验（P0 越权防护）：资源属于当前登录客户才返回 True。

    任何按订单号执行的操作（读或写）都必须先过这里；不归属时调用方统一
    按「未找到」处理，不泄露订单存在性与任何内容。
    """
    order_no, customer_id = (order_no or "").strip().upper(), (customer_id or "").strip()
    if not order_no or not customer_id:
        return False

    def _check(db) -> bool:
        row = db.scalar(select(Order.customer_id).where(Order.order_no == order_no))
        return bool(row) and row == customer_id

    if session is not None:
        return _check(session)
    with session_scope() as session_scope_outer:
        return _check(session_scope_outer)


def order_brief(order: Order) -> dict:
    return {
        "order_no": order.order_no,
        "customer_id": order.customer_id,
        "customer_name": order.customer_name,
        "product_name": order.product_name,
        "status": order.status,
        "amount_yuan": round((order.amount_cents or 0) / 100, 2),
        "quantity": order.quantity,
        "created_at": order.created_at.isoformat() if order.created_at else "",
        "delivered_at": order.delivered_at.isoformat() if order.delivered_at else "",
        "days_since_delivery": days_since_delivery(order.delivered_at),
    }


def recent_orders(*, customer_id: str = "", phone: str = "", limit: int = 5) -> list[dict]:
    """The customer's latest orders, newest first — the shortlist to offer."""
    customer_id = (customer_id or "").strip()
    phone = (phone or "").strip()
    if not customer_id and not phone:
        return []
    _ensure_schema()
    with session_scope() as session:
        statement = select(Order)
        statement = statement.where(
            Order.customer_id == customer_id if customer_id else Order.customer_phone == phone
        )
        orders = session.scalars(
            statement.order_by(Order.created_at.desc()).limit(max(1, min(limit, 10)))
        ).all()
        return [order_brief(order) for order in orders]


def list_customers(limit: int = 100) -> list[dict]:
    """Who the desk can open a case for — enough to drive a selector."""
    _ensure_schema()
    with session_scope() as session:
        rows = session.execute(
            select(
                Order.customer_id,
                Order.customer_name,
                Order.customer_phone,
                func.count(Order.id).label("orders"),
            )
            .group_by(Order.customer_id, Order.customer_name, Order.customer_phone)
            .order_by(Order.customer_id)
            .limit(max(1, limit))
        ).all()
        return [
            {
                "customer_id": row.customer_id,
                "customer_name": row.customer_name,
                "phone": mask_phone(row.customer_phone),
                "orders": row.orders,
            }
            for row in rows
        ]


def _hours_since(moment) -> float | None:
    if moment is None:
        return None
    now = datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return (now - moment).total_seconds() / 3600


def customer_profile(*, customer_id: str = "", phone: str = "", limit: int = 20) -> dict:
    """Everything the desk should know *before* the customer types anything.

    Support is not an interrogation: the agent opens the case with the account
    already loaded — orders, open refunds, open tickets, and the handful of
    items that actually need a decision. Whoever is at the desk never has to ask
    for an order number to get started.
    """
    identity = resolve_identity(customer_id=customer_id, phone=phone)
    if identity is None or not identity.known:
        return {"known": False}
    _ensure_schema()
    with session_scope() as session:
        if identity.customer_id:
            where = Order.customer_id == identity.customer_id
        else:
            where = Order.customer_phone == identity.phone
        orders = session.scalars(
            select(Order).where(where).order_by(Order.created_at.desc()).limit(max(1, limit))
        ).all()
        order_nos = [order.order_no for order in orders]
        refunds = (
            session.scalars(
                select(Refund).where(
                    Refund.order_no.in_(order_nos),
                    Refund.status.in_(("accepted", "processing")),
                )
            ).all()
            if order_nos
            else []
        )
        tickets = (
            session.scalars(
                select(Ticket).where(Ticket.order_no.in_(order_nos), Ticket.status == "open")
            ).all()
            if order_nos
            else []
        )
        briefs = [order_brief(order) for order in orders]
        attention = _attention(briefs)
        facts = session.scalars(
            select(CustomerFact)
            .where(CustomerFact.customer_id == identity.customer_id)
            .order_by(CustomerFact.created_at.desc())
            .limit(10)
        ).all() if identity.customer_id else []
        profile = {
            "known": True,
            "customer": {
                "customer_id": identity.customer_id,
                "customer_name": identity.customer_name,
                "phone": mask_phone(identity.phone),
            },
            "orders": briefs,
            "open_refunds": [
                {
                    "refund_no": refund.refund_no,
                    "order_no": refund.order_no,
                    "amount_yuan": round((refund.amount_cents or 0) / 100, 2),
                    "status": refund.status,
                }
                for refund in refunds
            ],
            "open_tickets": [
                {
                    "ticket_no": ticket.ticket_no,
                    "order_no": ticket.order_no,
                    "category": ticket.category,
                    "status": ticket.status,
                }
                for ticket in tickets
            ],
            "attention": attention,
            "facts": [
                {"kind": fact.kind, "fact": fact.fact, "at": fact.created_at.isoformat() if fact.created_at else ""}
                for fact in facts
            ],
        }
    # 承诺台账：先过期结算，再取名下有效承诺（跨会话的责任追踪）。
    commitments.mark_expired()
    profile["open_commitments"] = commitments.open_for(
        customer_id=identity.customer_id, order_nos=order_nos,
    )
    return profile


def _attention(briefs: list[dict]) -> list[dict]:
    """Rank the open loops the way an after-sales agent triages them."""
    items: list[dict] = []
    for brief in briefs:
        status = str(brief.get("status") or "")
        days = brief.get("days_since_delivery")
        item = {
            "order_no": brief["order_no"],
            "product_name": brief.get("product_name", ""),
            "amount_yuan": brief.get("amount_yuan", 0),
        }
        if status == "refunding":
            items.append({**item, "code": "refunding", "label": "退款处理中"})
        elif status == "paid":
            items.append({**item, "code": "not_shipped", "label": "待发货"})
        elif status == "shipped":
            items.append({**item, "code": "in_transit", "label": "运输中"})
        elif status == "delivered" and isinstance(days, int):
            if days <= 7:
                items.append({**item, "code": "returnable", "label": f"签收{days}天·可退"})
            else:
                items.append({**item, "code": "window_closed", "label": f"签收{days}天·超退期"})
    return items


@dataclass
class Memory:
    customer_id: str = ""
    phone: str = ""
    last_intent: str = ""
    last_order_no: str = ""
    candidates: list[dict] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    pending_refund: dict = field(default_factory=dict)
    pending_decision: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)

    @property
    def customer_name(self) -> str:
        for candidate in self.candidates:
            if candidate.get("customer_name"):
                return str(candidate["customer_name"])
        return ""


def recall(session_id: str) -> Memory:
    if not session_id:
        return Memory()
    try:
        _ensure_schema()
        with session_scope() as session:
            row = session.get(SessionMemory, session_id)
            if row is None:
                return Memory()
            return Memory(
                customer_id=row.customer_id or "",
                phone=row.phone or "",
                last_intent=row.last_intent or "",
                last_order_no=row.last_order_no or "",
                candidates=list(row.candidates or []),
                history=list(row.history or []),
                pending_refund=dict(row.pending_refund or {}),
                pending_decision=dict(row.pending_decision or {}),
                summary=dict(row.summary or {}),
            )
    except Exception:  # memory is an optimisation, never a dependency
        return Memory()


def remember(
    session_id: str,
    *,
    customer_id: str | None = None,
    phone: str | None = None,
    intent: str | None = None,
    order_no: str | None = None,
    candidates: list[dict] | None = None,
    history: list[dict] | None = None,
    pending_refund: dict | None = None,
    pending_decision: dict | None = None,
    summary: dict | None = None,
) -> None:
    if not session_id:
        return
    try:
        _ensure_schema()
        with session_scope() as session:
            row = session.get(SessionMemory, session_id)
            if row is None:
                row = SessionMemory(session_id=session_id, candidates=[])
                session.add(row)
            if customer_id is not None:
                row.customer_id = customer_id
            if phone is not None:
                row.phone = phone
            if intent is not None:
                row.last_intent = intent
            if order_no is not None:
                row.last_order_no = order_no
            if candidates is not None:
                row.candidates = candidates
            if history is not None:
                row.history = history
            if pending_refund is not None:
                row.pending_refund = pending_refund
            if pending_decision is not None:
                row.pending_decision = pending_decision
            if summary is not None:
                row.summary = summary
    except Exception:
        return


def append_history(session_id: str, *, role: str, content: str, limit: int = 12) -> None:
    """One line of dialogue for the agent's next turn to see.

    Only user/assistant text is kept — tool exchanges within a turn are
    summarised by the assistant's reply, which is all the next turn needs.
    """
    if not session_id or not content:
        return
    try:
        _ensure_schema()
        with session_scope() as session:
            row = session.get(SessionMemory, session_id)
            if row is None:
                row = SessionMemory(session_id=session_id, candidates=[], history=[])
                session.add(row)
            hist = list(row.history or [])
            hist.append({"role": role, "content": str(content)[:600]})
            del hist[: max(0, len(hist) - limit)]
            row.history = hist
    except Exception:
        return


def fold_summary(
    session_id: str,
    *,
    intent: str = "",
    order_no: str = "",
    actions: list[str] | None = None,
) -> None:
    """长对话压缩: fold the finished turn into the structured case summary.

    The verbatim history window is small (last 12 entries); everything older is
    compressed into a deterministic case card — topics discussed, orders
    touched, actions taken — which the next turn injects into the prompt. No
    model in the loop, so the summary can't hallucinate.
    """
    if not session_id:
        return
    try:
        _ensure_schema()
        with session_scope() as session:
            row = session.get(SessionMemory, session_id)
            if row is None:
                row = SessionMemory(session_id=session_id, candidates=[], history=[])
                session.add(row)
            card = dict(row.summary or {})
            card["turns"] = int(card.get("turns") or 0) + 1
            topics = [str(t) for t in (card.get("topics") or [])]
            if intent and intent != "chitchat" and intent not in topics:
                topics.append(intent)
            card["topics"] = topics[-8:]
            orders = [str(o) for o in (card.get("orders") or [])]
            if order_no and order_no not in orders:
                orders.append(order_no)
            card["orders"] = orders[-6:]
            acts = [str(a) for a in (card.get("actions") or [])]
            for action in (actions or [])[-4:]:
                if action and action not in acts:
                    acts.append(action)
            card["actions"] = acts[-8:]
            row.summary = card
    except Exception:
        return


def save_checkpoint(session_id: str, messages: list[dict]) -> None:
    """Persist the in-flight agent transcript (断点恢复).

    Called after every tool step of a turn. If the turn later dies (provider
    error, crash), the next turn resumes from this transcript instead of
    replaying the tools from scratch.
    """
    if not session_id:
        return
    try:
        _ensure_schema()
        kept = [
            msg for msg in (messages or [])[-24:]
            if msg.get("role") in {"user", "assistant", "tool"}
        ]
        with session_scope() as session:
            row = session.get(SessionMemory, session_id)
            if row is None:
                row = SessionMemory(session_id=session_id, candidates=[], history=[])
                session.add(row)
            row.checkpoint = kept
    except Exception:
        return


def load_checkpoint(session_id: str) -> list[dict]:
    """The saved transcript of the last unfinished turn, if any."""
    if not session_id:
        return []
    try:
        _ensure_schema()
        with session_scope() as session:
            row = session.get(SessionMemory, session_id)
            return list(row.checkpoint or []) if row is not None else []
    except Exception:
        return []


def clear_checkpoint(session_id: str) -> None:
    """A finished turn invalidates its checkpoint."""
    if not session_id:
        return
    try:
        _ensure_schema()
        with session_scope() as session:
            row = session.get(SessionMemory, session_id)
            if row is not None and row.checkpoint:
                row.checkpoint = []
    except Exception:
        return


def sync_business_state(session_id: str, order_no: str) -> dict:
    """写后同步：业务库是唯一事实源，写操作成功后立刻把订单快照写入会话记忆。

    例如待发货订单极速退款：同一数据库事务里订单状态改为 refunded、退款单落库；
    事务提交后这个函数把最新状态写进 `summary.order_state[order_no]`，并撤销
    已过期的待确认退款报价。因此"对话记忆"不会停留在退款前的旧状态。
    """
    if not session_id or not order_no:
        return {}
    try:
        _ensure_schema()
        with session_scope() as session:
            order = session.scalar(select(Order).where(Order.order_no == order_no))
            refund = session.scalar(
                select(Refund).where(Refund.order_no == order_no)
                .order_by(Refund.created_at.desc())
            )
            snapshot = {
                "status": str(order.status) if order is not None else "",
                "refund_no": refund.refund_no if refund is not None else "",
                "refund_status": refund.status if refund is not None else "",
                "synced_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        with session_scope() as session:
            row = session.get(SessionMemory, session_id)
            if row is None:
                row = SessionMemory(session_id=session_id, candidates=[], history=[])
                session.add(row)
            summary = dict(row.summary or {})
            states = dict(summary.get("order_state") or {})
            states[order_no] = snapshot
            summary["order_state"] = states
            row.summary = summary
            if snapshot["status"] in {"refunding", "refunded"}:
                row.pending_refund = {}
        return snapshot
    except Exception:
        return {}


def reconcile_memory(session_id: str, profile: dict | None) -> list[str]:
    """读前校验：每轮开始时用数据库订正会话记忆，返回被修正的订单号列表。

    写操作也可能发生在对话之外（审批 API、客服后台、定时任务）；这种情况下
    "写后同步"来不及覆盖，读前校验兜底：以 profile（来自 DB）为准刷新快照，
    并清掉与当前状态冲突的待确认退款报价。
    """
    if not session_id or not profile:
        return []
    changed: list[str] = []
    try:
        _ensure_schema()
        current = {
            str(order["order_no"]): str(order.get("status") or "")
            for order in (profile.get("orders") or [])
        }
        with session_scope() as session:
            row = session.get(SessionMemory, session_id)
            if row is None:
                return []
            summary = dict(row.summary or {})
            states = dict(summary.get("order_state") or {})
            for order_no, status in current.items():
                if states.get(order_no, {}).get("status") != status:
                    states[order_no] = {
                        **states.get(order_no, {}),
                        "status": status,
                        "synced_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "source": "read_reconcile",
                    }
                    changed.append(order_no)
            summary["order_state"] = states
            row.summary = summary
            pending = dict(row.pending_refund or {})
            if pending.get("order_no") and current.get(pending["order_no"]) in {"refunding", "refunded", "closed"}:
                row.pending_refund = {}
                changed.append(str(pending["order_no"]))
    except Exception:
        return []
    return changed


def record_fact(customer_id: str, *, kind: str, fact: str, session_id: str = "") -> None:
    """P1-1 跨会话画像：写一条带时间戳的事实（同日同文去重）。

    会话结束会话记忆就废了；画像跟 customer_id 走。典型事实：
    「对 WAxxx 发起过退款」「表达强烈不满，提及投诉」「要求转人工 2 次」。
    """
    customer_id = (customer_id or "").strip()
    fact = (fact or "").strip()[:200]
    if not customer_id or not fact:
        return
    try:
        _ensure_schema()
        with session_scope() as session:
            duplicate = session.scalar(
                select(CustomerFact).where(
                    CustomerFact.customer_id == customer_id,
                    CustomerFact.fact == fact,
                    CustomerFact.created_at >= datetime.now(timezone.utc).replace(
                        hour=0, minute=0, second=0, microsecond=0
                    ),
                )
            )
            if duplicate is not None:
                return
            session.add(CustomerFact(
                customer_id=customer_id, kind=kind, fact=fact, session_id=session_id,
            ))
    except Exception:
        return


def pending_ticket_results(session_id: str) -> list[dict]:
    """P1-2 工单回写：取出本会话名下工单的新回执并标记已注入（消费即清）。

    后端 session 单飞锁保证同一会话不会并发消费同一条回执。
    """
    if not session_id:
        return []
    try:
        _ensure_schema()
        results: list[dict] = []
        now = datetime.now(timezone.utc)
        with session_scope() as session:
            rows = session.execute(
                select(TicketUpdate, Ticket)
                .join(Ticket, Ticket.ticket_no == TicketUpdate.ticket_no)
                .where(
                    Ticket.session_id == session_id,
                    TicketUpdate.injected.is_(False),
                )
                .order_by(TicketUpdate.created_at)
            ).all()
            for update, ticket in rows:
                update.injected = True
                results.append({
                    "ticket_no": update.ticket_no,
                    "order_no": update.order_no or ticket.order_no,
                    "category": ticket.category,
                    "status": update.status,
                    "note": update.note,
                })
        return results
    except Exception:
        return []


def pick_candidate(text: str, candidates: list[dict]) -> str:
    """Resolve "第二个" / "3" / "那个耳机" to an order number from the shortlist."""
    if not candidates:
        return ""
    body = (text or "").strip()
    if not body:
        return ""

    direct = ORDER_NO_RE.search(body)
    if direct:
        wanted = direct.group(1).upper()
        return next(
            (c["order_no"] for c in candidates if c.get("order_no", "").upper() == wanted),
            wanted,
        )

    if any(word in body for word in ("最后", "最新")):
        return str(candidates[0].get("order_no") or "")

    ordinal = _ORDINAL_RE.search(body)
    if ordinal:
        token = ordinal.group(1)
        index = _DIGITS.get(token) or _HAN.get(token) or 0
        if 1 <= index <= len(candidates):
            return str(candidates[index - 1].get("order_no") or "")

    for candidate in candidates:
        product = str(candidate.get("product_name") or "")
        if len(product) >= 2 and product[:2] in body:
            return str(candidate.get("order_no") or "")
        status = str(candidate.get("status") or "")
        if len(status) >= 2 and status in body:
            return str(candidate.get("order_no") or "")
    return ""


__all__ = [
    "Identity",
    "Memory",
    "looks_like_phone",
    "mask_phone",
    "order_brief",
    "pick_candidate",
    "recall",
    "recent_orders",
    "remember",
    "resolve_identity",
]
