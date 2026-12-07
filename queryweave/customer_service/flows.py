"""确定性流程引擎：只执行 playbook 里的步骤，不定义业务规则。

规则唯一来源是 data/public/service_playbook.json（由公开工单数据集 +
Bitext 话术 + Wikipedia ITIL 规范生成，见 playbook.py / /v1/playbook/stats）。

    运行时零业务分支 —— 场景条件、步骤、审批门槛、工单参数、回复文案全部读配置
    未覆盖的情形     —— 配置里的人工核实兜底场景，Agent 不能自行发挥
    步骤可见         —— 每步通过 SSE `flow_step` 事件推送
    可中断           —— cancel() 置为 cancelled，后续步骤永不执行
    可审批           —— 仅配置里标了 high_amount 门槛的步骤会暂停
    可审计           —— 每步参数、结果摘要、状态、审批人落 cs_flow_runs
    幂等             —— 每次运行一个 idempotency_key；写工具自身也有幂等键

模型可以理解意图、提问、确认，但不能自己执行写操作，也不能改写流程目录。
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from . import customers, playbook
from .db import init_schema, session_scope
from .models import FlowRun, Order

FLOW_CATALOG: list[dict] = playbook.scenarios()


def _approval_threshold() -> int:
    return playbook.approval_threshold()

# 工具网关白名单：流程只能调用登记过的工具，Agent 无法注入任意调用。
_ALLOWED_TOOLS = {
    "query_order", "check_return_eligibility", "create_refund", "instant_refund",
    "create_ticket", "change_address", "classify_ticket", "audit",
}


def catalog() -> list[dict]:
    """流程目录（含公开数据依据）直接来自 playbook，无需读代码核对。"""
    return playbook.catalog()


def sources() -> list[dict]:
    return playbook.load()["sources"]


def _order_facts(order_no: str) -> dict:
    with session_scope() as session:
        order = session.scalar(select(Order).where(Order.order_no == order_no))
        if order is None:
            return {"found": False}
        days = None
        if order.delivered_at is not None:
            delivered = order.delivered_at
            if delivered.tzinfo is None:
                delivered = delivered.replace(tzinfo=UTC)
            days = (datetime.now(UTC) - delivered).days
        return {
            "found": True,
            "status": str(order.status or ""),
            "amount_cents": int(order.amount_cents or 0),
            "days_since_delivery": days,
        }


def order_facts(order_no: str) -> dict:
    """供工作流/Agent 读取订单事实（状态、金额、签收天数）以决定快捷路径。"""
    return _order_facts((order_no or "").strip().upper())


def build_steps(kind: str, facts: dict) -> tuple[list[dict], str]:
    """通用条件求值：命中 playbook 里第一条满足条件的场景（配置决定优先级）。"""
    for item in playbook.scenarios():
        if playbook.matches(item["match"], kind=kind, facts=facts):
            return [dict(step) for step in item["steps"]], item["scenario"]
    fallback = playbook.fallback_scenario(kind)
    return [dict(step) for step in fallback["steps"]], fallback["scenario"]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _as_dict(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(str(raw))
    except Exception:
        return {"raw": str(raw)}


def _digest(value: Any, limit: int = 220) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text[:limit]


def _emit(sink, state: dict, index: int, phase: str, detail: str = "") -> None:
    if sink is None:
        return
    try:
        sink({
            "event": "flow_step",
            "run_id": state["run_id"],
            "kind": state["kind"],
            "no": index + 1,
            "total": len(state["steps"]),
            "label": state["steps"][index]["label"],
            "phase": phase,
            "status": state["steps"][index]["status"],
            "detail": detail,
            "flow_status": state["status"],
            "scenario": state["decision"].get("scenario", ""),
        })
    except Exception:
        pass


def _persist(state: dict) -> None:
    with session_scope() as session:
        row = session.scalar(select(FlowRun).where(FlowRun.run_id == state["run_id"]))
        if row is None:
            row = FlowRun(
                run_id=state["run_id"],
                session_id=state["session_id"],
                kind=state["kind"],
                idempotency_key=state["idempotency_key"],
            )
            session.add(row)
        row.order_no = state["order_no"]
        row.status = state["status"]
        row.current = state["current"]
        row.steps = state["steps"]
        row.payload = state["payload"]
        row.decision = state["decision"]
        row.approver = state.get("approver", "")


def _state_from_row(row: FlowRun) -> dict:
    return {
        "run_id": row.run_id,
        "session_id": row.session_id,
        "kind": row.kind,
        "order_no": row.order_no or "",
        "status": row.status,
        "current": row.current or 0,
        "steps": list(row.steps or []),
        "payload": dict(row.payload or {}),
        "decision": dict(row.decision or {}),
        "idempotency_key": row.idempotency_key,
        "approver": row.approver or "",
        "confirmed": True,
    }


def _needs_approval(state: dict, step: dict) -> bool:
    # 只有决策表里的 high_amount 门槛会触发审批；改址/工单永不需要审批。
    return step.get("gate") == "high_amount" and (
        int(state["decision"].get("amount_cents") or 0) >= _approval_threshold()
    )


async def _guarded(coro, name: str) -> Any:
    """全链路工具超时：流程里任何一步卡死都不能挂住事件循环。

    超时阈值与 workflow.TOOL_TIMEOUT_S 保持一致（懒加载避免循环导入）。
    """
    from .workflow import TOOL_TIMEOUT_S

    try:
        return await asyncio.wait_for(coro, timeout=TOOL_TIMEOUT_S)
    except asyncio.TimeoutError:
        return {
            "ok": False,
            "timeout": True,
            "message": f"步骤 {name} 执行超过 {TOOL_TIMEOUT_S:.0f}s，已中断。",
        }


async def _run_tool(state: dict, step: dict, name: str) -> dict:
    """统一工具网关：白名单 → 参数构造 → 执行 → 结构化结果。

    步骤的业务参数（工单类别/优先级/摘要）来自 playbook 的 step.ticket，
    运行时不按场景名做分支判断。
    """
    from queryweave.agent.tools.customer_service import (
        ChangeAddressTool,
        CheckReturnEligibilityTool,
        CreateRefundTool,
        CreateTicketTool,
        InstantRefundTool,
        QueryOrderTool,
        refund_confirmation,
    )

    if name not in _ALLOWED_TOOLS:
        return {"ok": False, "message": f"工具 {name} 未在网关白名单中"}
    if name == "audit":
        return {"ok": True, "message": "流程步骤已归档", "idempotency_key": state["idempotency_key"]}

    order_no = state["order_no"]
    payload = state["payload"]

    if name == "query_order":
        return _as_dict(await _guarded(QueryOrderTool().execute(order_no=order_no), name))
    if name == "check_return_eligibility":
        reason = str(payload.get("reason") or "no_reason")
        return _as_dict(await _guarded(
            CheckReturnEligibilityTool().execute(order_no=order_no, reason=reason), name,
        ))
    if name == "classify_ticket":
        # 队列、ITIL 类型、优先级与 SLA 全部来自公开数据生成的 playbook。
        from queryweave.agent.tools.customer_service import _normalize_ticket

        config = playbook.load()
        facts = _order_facts(order_no)
        category = str(payload.get("category") or "other")
        # 类别归一：漏发/缺发/错发等商家责任关键词强制 quality/high。
        category, _forced = _normalize_ticket(
            category, str(payload.get("reason") or ""), "normal",
        )
        route = config["routing"].get(category, config["routing"]["other"])
        large = int(facts.get("amount_cents") or 0) >= _approval_threshold()
        priority = "high" if (large or route["priority"] == "high") else route["priority"]
        return {
            "ok": True,
            "priority": priority,
            "queue": route["queue"],
            "itil_type": route["itil_type"],
            "sla": config["sla"][priority]["first_response"] if priority in config["sla"] else config["sla"]["low"]["first_response"],
            "evidence": route["evidence"],
            "category": category,
        }
    if name == "create_ticket":
        meta = step.get("ticket") or {}
        priority = str(
            meta.get("priority")
            or state["decision"].get("ticket_priority")
            or payload.get("priority")
            or "normal"
        )
        category = str(meta.get("category") or payload.get("category") or "other")
        summary = str(meta.get("summary") or payload.get("reason") or "客户要求人工介入")
        return _as_dict(await _guarded(CreateTicketTool().execute(
            order_no=order_no, category=category, summary=summary, priority=priority,
            session_id=str(state.get("session_id") or ""),
        ), name))
    if name == "instant_refund":
        # 待发货极速退款不需要确认门禁：决策表已核验状态，业务上无退货风险。
        return _as_dict(await _guarded(InstantRefundTool().execute(
            order_no=order_no, reason=str(payload.get("reason") or "unshipped_cancel"),
        ), name))
    if name == "create_refund":
        reason = str(payload.get("reason") or "no_reason")
        if state.get("confirmed"):
            with refund_confirmation(order_no):
                return _as_dict(await _guarded(
                    CreateRefundTool().execute(order_no=order_no, reason=reason), name,
                ))
        return {"ok": False, "needs_confirmation": True, "message": "退款需要用户明确确认"}
    if name == "change_address":
        address = str(payload.get("new_address") or "").strip()
        if not address:
            return {"ok": False, "message": "缺少完整新地址，请提供省市区、详细地址、收件人与电话。"}
        return _as_dict(await _guarded(
            ChangeAddressTool().execute(order_no=order_no, new_address=address), name,
        ))
    return {"ok": False, "message": "未实现的步骤"}


def _collect(state: dict, name: str, result: dict) -> None:
    decision = state["decision"]
    if name == "query_order" and result.get("order"):
        order = result["order"]
        decision["amount_cents"] = order.get("amount_cents")
        decision["order_status"] = order.get("status")
    if name == "check_return_eligibility" and result.get("decision"):
        decision["allowed"] = bool(result["decision"].get("allowed"))
    if name == "classify_ticket" and result.get("priority"):
        decision["ticket_priority"] = result["priority"]
        decision["ticket_queue"] = result.get("queue", "")
        decision["itil_type"] = result.get("itil_type", "")
        decision["ticket_sla"] = result.get("sla", "")
    if result.get("refund_no"):
        decision["refund_no"] = result["refund_no"]
        decision["refund_created"] = True
    if result.get("instant"):
        decision["instant_refund"] = True
    if result.get("ticket_no"):
        decision["ticket_no"] = result["ticket_no"]
    if name == "change_address" and result.get("ok"):
        decision["address_updated"] = True
    if result.get("idempotency_key"):
        decision["step_idempotency_key"] = result["idempotency_key"]


def _answer(state: dict, extra: str = "") -> str:
    """回复文案完全来自 playbook：运行时只把工具产出的单号填进模板。"""
    decision = state["decision"]
    values = {
        "run_id": state["run_id"],
        "order_no": state["order_no"],
        "scenario": decision.get("scenario", ""),
        "refund_no": decision.get("refund_no", ""),
        "ticket_no": decision.get("ticket_no", ""),
        "threshold_yuan": playbook.threshold_yuan(),
        "step_no": str(int(state.get("current") or 0) + 1),
        "reason": extra or "执行失败",
        "amount_yuan": f"{int(decision.get('amount_cents') or 0) / 100:.2f}",
    }
    text = playbook.answer_template(values["scenario"], state["status"], values)
    if extra and state["status"] != "failed":
        text += f"\n{extra}"
    return text


def _result(state: dict, extra: str = "") -> dict:
    return {
        "ok": state["status"] == "done",
        "run_id": state["run_id"],
        "kind": state["kind"],
        "order_no": state["order_no"],
        "scenario": state["decision"].get("scenario", ""),
        "status": state["status"],
        "answer": _answer(state, extra),
        "message": _answer(state, extra),
        "decision": {
            **state["decision"],
            "order_no": state["order_no"],
            "flow_run_id": state["run_id"],
            "flow_status": state["status"],
            "flow_kind": state["kind"],
            "flow_steps": [
                {"label": s["label"], "status": s["status"]} for s in state["steps"]
            ],
            "idempotency_key": state["idempotency_key"],
        },
        "options": [],
    }


async def _advance(state: dict, on_event) -> dict:
    steps = state["steps"]
    for index in range(state["current"], len(steps)):
        step = steps[index]
        step["status"] = "running"
        _emit(on_event, state, index, "start")

        if step["key"] == "approval":
            if _needs_approval(state, step) and step.get("approved_by", "") == "":
                step["status"] = "waiting_approval"
                state["status"] = "pending_approval"
                state["current"] = index
                _persist(state)
                _emit(on_event, state, index, "end", "等待人工审批，流程已暂停")
                return _result(state)
            step["status"] = "approved" if _needs_approval(state, step) else "skipped"
            detail = f"审批人：{step.get('approved_by') or '无需审批'}"
        elif step.get("retrieve"):
            from .retrieval import search

            hits = search(str(step["retrieve"]), top_k=2)
            state["decision"]["policy_docs"] = hits.doc_ids
            step["status"] = "done"
            detail = "命中：" + "、".join(hits.doc_ids) if hits.doc_ids else "无命中"
        else:
            name = step.get("tool", "")
            started = time.perf_counter()
            result = await _run_tool(state, step, name)
            elapsed = int((time.perf_counter() - started) * 1000)
            _collect(state, name, result)
            step["latency_ms"] = elapsed
            step["result"] = _digest(result)
            if not result.get("ok") and not result.get("found"):
                step["status"] = "failed"
                state["status"] = "failed"
                state["current"] = index
                _persist(state)
                _emit(on_event, state, index, "end", str(result.get("message") or "执行失败")[:120])
                return _result(state, str(result.get("message") or "执行失败"))
            step["status"] = "done"
            detail = _digest(result, 120)
            if step.get("write") and result.get("ok"):
                # 一致性：业务库写成功后立即同步会话记忆，不等下一轮对话。
                from . import customers

                customers.sync_business_state(state["session_id"], state["order_no"])
                if on_event:
                    try:
                        on_event({
                            "event": "memory_sync",
                            "order_no": state["order_no"],
                            "trigger": name,
                        })
                    except Exception:
                        pass

        step["at"] = _now()
        state["current"] = index + 1
        state["status"] = "running"
        _persist(state)
        _emit(on_event, state, index, "end", detail)

    state["status"] = "done"
    _persist(state)
    return _result(state)


async def start(
    *,
    kind: str,
    session_id: str,
    order_no: str = "",
    payload: dict | None = None,
    on_event=None,
    confirmed: bool = False,
    customer_id: str = "",
) -> dict:
    """启动一次确定性流程：先读订单事实，再按决策表生成步骤。"""
    init_schema()
    kind = (kind or "").strip()
    if kind not in {"refund", "address_change", "ticket", "resend"}:
        return {"ok": False, "answer": f"未知流程类型：{kind}", "decision": {}, "options": []}
    order_no = (order_no or "").upper()
    # P0 越权防护：带订单号的写流程必须属于登录客户；不归属统一按「未找到」
    # 返回，不泄露存在性。快速路径/挂起消费/点击选项的所有调用方都要传身份。
    if order_no and customer_id and not customers.order_owned(order_no, customer_id):
        return {
            "ok": False, "status": "not_found",
            "answer": "未找到您名下的该订单，请核对订单号。",
            "decision": {}, "options": [],
        }
    facts = _order_facts(order_no) if order_no else {"found": False}
    if not facts.get("found"):
        if kind == "ticket" and not order_no:
            # 纯咨询类人工请求可以不带订单号：跳过订单核验步骤。
            facts = {"found": True, "status": "", "amount_cents": 0, "days_since_delivery": None}
            ticket_scenario = playbook.fallback_scenario("ticket")
            steps = [
                dict(step) for step in ticket_scenario["steps"]
                if step.get("tool") != "query_order"
            ]
            scenario = "ticket"
        else:
            return {"ok": False, "answer": "订单不存在，请先确认订单号。", "decision": {}, "options": []}
    else:
        steps, scenario = build_steps(kind, facts)
    run_id = f"fl_{datetime.now(UTC):%Y%m%d%H%M%S}{secrets.token_hex(3)}"
    # 幂等启动：幂等键取 (kind, order_no/session_id) 而不是 run_id——
    # run_id 每次都是新的，键里带它就等于没有幂等。同一订单同一 kind
    # 已有进行中的流程时直接复用，绝不起第二条；FOR UPDATE 锁订单行，
    # 并发两次 start 在此串行化，第二次必然能看到第一次落库的流程。
    flow_key = f"flow:{kind}:{order_no or session_id}"
    if order_no:
        with session_scope() as session:
            session.execute(
                select(Order).where(Order.order_no == order_no).with_for_update()
            )
            active = session.scalar(
                select(FlowRun).where(
                    FlowRun.kind == kind,
                    FlowRun.order_no == order_no,
                    FlowRun.status.in_(("running", "pending_approval")),
                )
            )
            if active is not None:
                return {**_result(_state_from_row(active)), "reused": True}
    # 键被历史流程占用（同订单同 kind 的第二轮合法请求）时追加 run_id，
    # 保证唯一约束不被打破；退款类重复本就被上面的复用与工具层查重挡住。
    with session_scope() as session:
        taken = session.scalar(
            select(FlowRun.idempotency_key).where(FlowRun.idempotency_key == flow_key)
        )
        if taken is not None:
            flow_key = f"{flow_key}:{run_id}"
    state: dict = {
        "run_id": run_id,
        "session_id": session_id,
        "kind": kind,
        "order_no": (order_no or "").upper(),
        "status": "running",
        "current": 0,
        "steps": [
            {**step, "status": "pending", "result": "", "at": "", "approved_by": ""}
            for step in steps
        ],
        "payload": dict(payload or {}),
        "decision": {
            "scenario": scenario,
            "order_status": facts["status"],
            "amount_cents": facts["amount_cents"],
            "days_since_delivery": facts["days_since_delivery"],
        },
        "idempotency_key": flow_key,
        "approver": "",
        "confirmed": bool(confirmed),
    }
    if on_event:
        try:
            on_event({
                "event": "flow_start",
                "run_id": run_id, "kind": kind, "scenario": scenario,
                "steps": [step["label"] for step in steps],
            })
        except Exception:
            pass
    _persist(state)
    return await _advance(state, on_event)


async def approve(run_id: str, approver: str, on_event=None) -> dict:
    """人工审批通过：从暂停的审批步继续执行剩余步骤。"""
    init_schema()
    with session_scope() as session:
        row = session.scalar(select(FlowRun).where(FlowRun.run_id == run_id))
        if row is None:
            return {"ok": False, "answer": "流程不存在。", "decision": {}, "options": []}
        state = _state_from_row(row)
    if state["status"] != "pending_approval":
        return {"ok": False, "answer": f"当前状态 {state['status']} 不可审批。", "decision": {}, "options": []}
    index = state["current"]
    state["steps"][index]["approved_by"] = approver or "人工审批"
    state["steps"][index]["status"] = "approved"
    state["approver"] = approver or "人工审批"
    state["status"] = "running"
    state["current"] = index + 1
    state["confirmed"] = True
    _persist(state)
    _emit(on_event, state, index, "end", f"审批通过：{state['approver']}")
    outcome = await _advance(state, on_event)
    if outcome.get("ok") and state["kind"] == "refund":
        from . import customers

        customers.remember(state["session_id"], pending_refund={})
    return outcome


def cancel(run_id: str, reason: str = "", on_event=None) -> dict:
    """中断流程：未执行的步骤永不运行。"""
    init_schema()
    with session_scope() as session:
        row = session.scalar(select(FlowRun).where(FlowRun.run_id == run_id))
        if row is None:
            return {"ok": False, "answer": "流程不存在。", "decision": {}, "options": []}
        state = _state_from_row(row)
    if state["status"] in {"done", "cancelled"}:
        return {"ok": False, "answer": f"当前状态 {state['status']} 无需中断。", "decision": {}, "options": []}
    for step in state["steps"][state["current"]:]:
        step["status"] = "cancelled"
    state["status"] = "cancelled"
    state["decision"]["cancel_reason"] = reason
    _persist(state)
    if on_event and state["current"] < len(state["steps"]):
        _emit(on_event, state, state["current"], "end", "已中断")
    if state["kind"] == "refund":
        from . import customers

        customers.remember(state["session_id"], pending_refund={})
    return _result(state)


def get(run_id: str) -> dict | None:
    init_schema()
    with session_scope() as session:
        row = session.scalar(select(FlowRun).where(FlowRun.run_id == run_id))
        return _state_from_row(row) if row is not None else None


def for_session(session_id: str, limit: int = 10) -> list[dict]:
    init_schema()
    with session_scope() as session:
        rows = session.scalars(
            select(FlowRun).where(FlowRun.session_id == session_id)
            .order_by(FlowRun.created_at.desc()).limit(limit)
        ).all()
        return [_state_from_row(row) for row in rows]


def stats() -> dict:
    init_schema()
    with session_scope() as session:
        rows = session.scalars(select(FlowRun)).all()
        return {
            "total": len(rows),
            "pending_approval": sum(1 for row in rows if row.status == "pending_approval"),
            "done": sum(1 for row in rows if row.status == "done"),
            "cancelled": sum(1 for row in rows if row.status == "cancelled"),
        }
