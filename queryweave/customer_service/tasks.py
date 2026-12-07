"""Deterministic support workflow. The model writes; this file decides.

Why a boundary at all
---------------------
A support desk fails in ways a chat model cannot be trusted to avoid: refunding
someone twice, refunding outside the return window, answering for the wrong
person on a shared phone, inventing a parcel update. Those are *process*
properties, so they live in code, not in a prompt:

    workflow  identity → order anchoring → which actions are legal now →
              confirmation gate → tool call → audit record
    agent     understand free text, pick a catalogue intent, explain a result,
              answer open policy questions

Everything the customer may do next is an ``Option`` with an id. The desk renders
them as buttons, so a whole case can be closed by clicking, every branch is
reachable without a model, and the same ids drive the eval suite.

Business rules encoded here (how real after-sales desks actually work):

* Never refund on the strength of the word "退款" — quote the amount, then require
  an explicit confirmation.
* Out of the seven-day window ⇒ no "no-reason refund" button at all; only the
  quality channel remains.
* A shared phone resolves to several people; the order, not the phone, decides
  who the customer is.
* Every terminal action leaves a refund/ticket number behind, so the next turn —
  or a human — can pick the case up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

STATUS_LABELS = {
    "paid": "待发货",
    "shipped": "已发货",
    "delivered": "已签收",
    "refunding": "退款中",
    "refunded": "已退款",
    "closed": "已完成",
    "cancelled": "已取消",
}

# ``order:`` continues the previous question with a chosen order; ``act:`` starts
# or advances a task step.
ORDER_PREFIX = "order:"
ACT_PREFIX = "act:"

# 并非所有咨询都针对某笔订单：账户级/平台级问题同样要能开口。
GENERAL_TOPIC_HINT = "如果不是订单的事，像国家补贴、活动优惠这类，也随时可以问我～"


def option(option_id: str, label: str, kind: str = "action") -> dict:
    return {"id": option_id, "label": label, "kind": kind}


def is_order_choice(choice: str) -> bool:
    return (choice or "").startswith(ORDER_PREFIX)


def order_from_choice(choice: str) -> str:
    return (choice or "").split(":", 1)[1].strip().upper() if is_order_choice(choice) else ""


def next_options(decision: dict, *, order_no: str = "") -> list[dict]:
    """下一步选项：只在语义上说得通时出现，且随订单状态变化。

    已签收的订单不会再出现"查物流"；未发货的不会出现"申请退货"。
    这些选项由调用方以内联超链接的形式嵌入对话文字，不再渲染成按钮框。
    """
    shortlist = decision.get("pending_order_choice") or []
    if shortlist:
        return [
            option(
                ORDER_PREFIX + str(item["order_no"]),
                f"{index}. {item.get('product_name', '')} · "
                f"{STATUS_LABELS.get(str(item.get('status')), str(item.get('status') or ''))}",
                "order",
            )
            for index, item in enumerate(shortlist, start=1)
        ]

    # 查件确认丢件：由确定性履约单据办理，模型不碰资金动作。
    investigation = decision.get("investigation") or {}
    if investigation.get("status") == "confirmed_lost":
        return [
            option(f"{ACT_PREFIX}lost_refund", "办理全额退款并补偿"),
            option(f"{ACT_PREFIX}lost_resend", "补发一台新的"),
        ]

    # 挂起诉求（缺件）：平台定位下「补发」是商家履约责任——引导联系商家、
    # 商家超时可申请平台介入；「部分退款」是平台资金动作，直接办理。
    pending = decision.get("pending_decision") or {}
    if pending.get("order_no") and not decision.get("ticket_no") and not decision.get("refund_no"):
        return [
            option(f"{ACT_PREFIX}refund", "申请缺件部分退款"),
            option(f"{ACT_PREFIX}intervene", "申请平台介入"),
        ]

    # 已有明确产出（退款单/工单）时优先展示收尾动作，资格判断次之：
    # 模型可能核验过资格后走了升级路径，此时"确认退款"不再是正确下一步。
    if decision.get("refund_no"):
        return [option(f"{ACT_PREFIX}done", "好的，没问题")]
    if decision.get("ticket_no"):
        return [option(f"{ACT_PREFIX}done", "好的，我等联系")]
    if decision.get("flow_status") == "pending_approval":
        # 已进人工审批：此时再让客户"确认退款"没有意义，也不该重复发起流程。
        return []
    if str(decision.get("order_status") or "") in {"refunding", "refunded", "closed"}:
        return [
            option(f"{ACT_PREFIX}ticket", "退款进度咨询"),
            option(f"{ACT_PREFIX}done", "好的，我等联系"),
        ]
    if decision.get("allowed") is True and order_no:
        # Eligibility just passed: the only sensible next step is to confirm.
        return [
            option(f"{ACT_PREFIX}refund_confirm", "确认退款"),
            option(f"{ACT_PREFIX}cancel", "先不退"),
        ]
    if decision.get("allowed") is False and order_no:
        return [
            option(f"{ACT_PREFIX}quality", "申请质量问题处理"),
            option(f"{ACT_PREFIX}ticket", "转人工处理"),
        ]
    if not order_no:
        return []

    # 状态相关的常规选项：给之前先问自己"这个状态下这件事成立吗"。
    status = str(decision.get("order_status") or "")
    if status == "delivered":
        return [
            option(f"{ACT_PREFIX}refund", "申请退款"),
            option(f"{ACT_PREFIX}quality", "质量问题"),
            option(f"{ACT_PREFIX}ticket", "转人工处理"),
        ]
    if status == "shipped":
        return [
            option(f"{ACT_PREFIX}logistics", "查物流进度"),
            option(f"{ACT_PREFIX}ticket", "转人工处理"),
        ]
    if status == "paid":
        # 待发货：极速退款是主路径（无审批），催发货走人工。
        return [
            option(f"{ACT_PREFIX}refund", "取消订单并极速退款"),
            option(f"{ACT_PREFIX}ticket", "联系人工催发货"),
        ]
    if status == "refunding":
        return [
            option(f"{ACT_PREFIX}ticket", "退款进度咨询"),
            option(f"{ACT_PREFIX}done", "好的，我等联系"),
        ]
    return [option(f"{ACT_PREFIX}ticket", "转人工处理")]


def split_choice(choice: str) -> tuple[str, str]:
    """``act:refund:WA10000022`` → (``act:refund``, ``WA10000022``)."""
    parts = (choice or "").split(":")
    if len(parts) >= 3 and parts[0] == ACT_PREFIX.rstrip(":"):
        return f"{ACT_PREFIX}{parts[1].strip()}", parts[2].strip().upper()
    return choice, ""


def opening_answer(profile: dict) -> str:
    """The first thing the customer sees: their own case, already loaded.

    Templated on purpose — the greeting states facts (orders, refunds, windows)
    that must be exact, and it has to work before any model call succeeds.
    两段式开场：先定位订单（多单时问哪一单，订单文字即内嵌链接），再问意图。
    摸清用户意图之前不给操作链接。
    """
    orders = profile.get("orders") or []
    refunds = profile.get("open_refunds") or []

    lines = ["您好呀，我是 QueryWeave，有什么可以帮您的？"]
    if refunds:
        pending = "、".join(
            f"{item['refund_no']}（{item['order_no']}）" for item in refunds[:2]
        )
        lines.append(f"顺便说一下，您有退款还在处理中：{pending}，有需要随时跟我说～")

    if not orders:
        lines.append("我这边暂时没查到订单，您遇到什么事儿，跟我说说就好～")
        lines.append(GENERAL_TOPIC_HINT)
    else:
        # 一单和多单一视同仁：都列成可点击的订单，不替客户默认选定。
        # 开场也不假设客户一定是为订单而来，账户级问题同样可以直接问。
        lines.append(f"我这边看到您有 {len(orders)} 笔订单，想查哪一笔，点一下就好：")
        for index, order in enumerate(orders[:5], start=1):
            status = STATUS_LABELS.get(str(order.get("status")), str(order.get("status") or ""))
            label = f"{order['order_no']} {order.get('product_name', '')} · {status}"
            lines.append(f"{index}. [{label}]({ORDER_PREFIX}{order['order_no']})")
        if len(orders) > 5:
            lines.append(f"{len(orders[:5]) + 1}. 另外还有 {len(orders) - 5} 笔，需要的话我帮您 [转人工查询]({ACT_PREFIX}ticket)")
        lines.append("直接把订单号发给我也可以～")
        lines.append(GENERAL_TOPIC_HINT)
    return "\n".join(lines)


def ask_what_next(order: dict) -> str:
    """选单后的第二段：确认订单，先问意图——不预判、不给操作链接。"""
    order_no = str(order.get("order_no") or "")
    status = STATUS_LABELS.get(str(order.get("status")), str(order.get("status") or ""))
    return (
        f"好的～我们来看这笔订单：{order_no}（{order.get('product_name', '')} · {status}）。\n"
        "您想了解哪方面呢？物流、退款、质量问题或者发票，跟我说说就好～\n"
        + GENERAL_TOPIC_HINT
    )


@dataclass
class ChoiceOutcome:
    answer: str
    intent: str = "task"
    decision: dict = field(default_factory=dict)
    options: list[dict] = field(default_factory=list)
    payloads: list[tuple[str, Any]] = field(default_factory=list)


def _yuan(cents: int | None) -> str:
    return f"{(cents or 0) / 100:.2f}".rstrip("0").rstrip(".")


async def run_choice(
    choice: str,
    *,
    order_no: str,
    customer_name: str = "",
    call: Callable[..., Any],
    retrieve: Callable[..., list],
    allow_refund: bool = True,
) -> ChoiceOutcome | None:
    """Execute one clicked option; ``None`` for ids this module does not own."""
    from queryweave.agent.tools.customer_service import (
        CheckReturnEligibilityTool,
        QueryLogisticsTool,
        QueryOrderTool,
    )

    action = (choice or "").split(":", 1)[-1].strip().lower()
    who = "您好"  # 称呼不点名：统一"您好/您"

    if action == "logistics":
        if not order_no:
            return ChoiceOutcome("请先确认是哪一笔订单，我再帮您查物流。", "logistics")
        data = await call("query_logistics", QueryLogisticsTool(), order_no=order_no)
        hits = retrieve("物流延迟 超时 丢件 补发 处理", category="logistics")
        tracking = data.get("logistics") or data.get("tracking") or {}
        latest = tracking.get("latest") or tracking.get("latest_event") or ""
        raw_status = str(tracking.get("status") or data.get("status") or "")
        status_label = STATUS_LABELS.get(raw_status, raw_status)
        lines = [f"{who}，订单 {order_no} 的物流：{status_label or '暂无更新'}"]
        carrier = f"{tracking.get('carrier', '')} {tracking.get('tracking_no', '')}".strip()
        if carrier:
            lines.append(f"承运商：{carrier}")
        if latest:
            lines.append(f"最新节点：{latest}")
        if hits:
            lines.append(f"参考政策：{hits[0]['chunk']}")
        return ChoiceOutcome(
            "\n".join(lines),
            "logistics",
            {
                "order_no": order_no,
                "action": "logistics",
                # 让后续选项感知物流状态：已签收不再出现"查物流"。
                "order_status": raw_status,
            },
            next_options({"order_status": raw_status}, order_no=order_no),
        )

    if action == "refund":
        if not order_no:
            return ChoiceOutcome("请先确认是哪一笔订单，我再帮您判断能否退款。", "refund_eligibility")
        order_payload = (
            await call("query_order", QueryOrderTool(), order_no=order_no)
        ).get("order") or {}
        data = await call(
            "check_return_eligibility", CheckReturnEligibilityTool(),
            order_no=order_no, reason="no_reason",
        )
        verdict = data.get("decision") or {}
        if verdict.get("allowed"):
            cents = order_payload.get("amount_cents") or data.get("amount_cents")
            amount = _yuan(int(cents)) if cents is not None else str(
                order_payload.get("amount_yuan") or ""
            )
            reason_text = str(verdict.get("message") or "在七天无理由期内").rstrip("。")
            answer = (
                f"{who}，订单 {order_no} 符合退货条件（{reason_text}）。\n"
                f"确认后我立即发起退款，金额 ¥{amount}，原路退回，1-3 个工作日到账。"
            )
            return ChoiceOutcome(
                answer,
                "refund_eligibility",
                {"order_no": order_no, **verdict},
                [
                    option(f"{ACT_PREFIX}refund_confirm", f"确认退款 ¥{amount}"),
                    option(f"{ACT_PREFIX}cancel", "先不退"),
                ],
            )
        answer = (
            f"{who}，订单 {order_no} 暂时无法无理由退货："
            f"{verdict.get('message') or '不符合退货条件'}\n"
            "如果商品本身有质量问题，我可以按质量通道帮您处理。"
        )
        return ChoiceOutcome(
            answer,
            "refund_eligibility",
            {"order_no": order_no, **verdict},
            next_options({"allowed": False}, order_no=order_no),
        )

    # 退款确认 / 建工单 / 质量问题已由确定性流程引擎在 workflow 层接管，
    # 这里不再直接执行任何写操作（避免两条执行路径漂移）。

    if action in {"cancel", "done"}:
        return ChoiceOutcome(
            "好的，那就先不处理。有需要随时告诉我。",
            "chitchat",
            {"action": "task_closed"},
            [],
        )

    return None
