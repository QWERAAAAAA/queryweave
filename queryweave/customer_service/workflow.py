"""Task graph: deterministic steps per intent, one bounded completion to phrase.

Where the line sits
-------------------
Support work is a handful of auditable procedures — identify the customer, pin
the order, check what is legal now, confirm, act, record. That is workflow, and
it lives here: same path every time, testable without a model, impossible to
"forget" under a clever prompt.

The model keeps the jobs that need judgement: reading free text into an intent
(``router``), phrasing the result (``composer``), and answering open policy
questions from the knowledge base. It cannot invent a policy, a refund, or an
order number — those only arrive as tool payloads.

Clicked options (``tasks.run_choice``) take the deterministic path with no model
in the loop at all, so a whole case can be closed by tapping buttons.
"""

from __future__ import annotations

import asyncio
import contextvars
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from . import agent_loop, commitments, contracts, customers, escalation, flows, fulfillment, playbook, policy, signals, tasks
from .audit import TraceRecorder
from .llm import LLMResult
from .retrieval import search

# 客户口语里「缺件」的宽覆盖（挂起诉求检测用）：「少了一个」「缺了个」也算；
# 工单归一化用工具层的严格词表，两处松紧各司其职。
_MISSING_CLAIM_RE = re.compile(r"漏发|少发|缺发|错发|发错|寄错|漏装|少件|缺件|少[了个点]|缺[了个点]")

# Intents that need one concrete order. When the customer did not name one, the
# graph resolves it (session identity → their order list) instead of stopping to
# ask for an order number.
ORDER_SCOPED_INTENTS = frozenset({
    "order_status", "logistics", "refund_eligibility", "refund_progress",
    "address_change", "quality",
})

# Observer for streaming surfaces (SSE). Receives small dicts as the turn
# advances; it must never be able to break the turn.
EventSink = Callable[[dict], None]


def _emit(sink: EventSink | None, kind: str, **payload: Any) -> None:
    if sink is None:
        return
    try:
        sink({"event": kind, **payload})
    except Exception:  # a broken observer must not fail the turn
        pass

# Ablation switches. Contextvars rather than arguments because the graph branch
# lives several calls deep and runs concurrently across eval cases.
_RETRIEVAL_ENABLED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "cs_retrieval_enabled", default=True
)
_TOOLS_ENABLED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "cs_tools_enabled", default=True
)

# group -> (tools_enabled, retrieval_enabled)
ABLATIONS: dict[str, tuple[bool, bool]] = {
    "A": (False, False),  # LLM-only baseline, no evidence at all
    "B": (True, False),   # tools, no knowledge base
    "C": (True, True),    # shipped configuration
}


def _ablation_switches(group: str | None) -> tuple[bool, bool]:
    return ABLATIONS.get((group or "C").strip().upper(), ABLATIONS["C"])

# 注意结尾不能用 \b：汉字是 word 字符，「WA10000658订单」在数字与汉字
# 之间不产生词边界，订单号会漏提取（越权守卫因此被绕过过一次）。
ORDER_NO_RE = re.compile(r"\b(WA\d{8})(?!\d)")
# 订单号多打/少打一位（如 WA100000011）是真实出现过的模型幻觉，
# 标准位数正则匹配不到它，单独列违规格式直接判违规。
ORDER_NO_TYPO_RE = re.compile(r"\b(WA\d{9,})(?!\d)")
# 明确指向订单的说法才需要「选订单」：像「定制商品能否退款」这种
# 商品/政策类通用问句，即使客户已登录也不能当成订单范围问题。
_ORDER_REFERENCE_RE = re.compile(r"我的订单|这笔订单|这个订单|那笔订单|那个订单|我那单|我这单|刚才那单")
AMOUNT_RE = re.compile(r"(?:¥|￥)?\s?(\d{2,6}(?:\.\d{1,2})?)\s?(?:元|块)")
# 用户明确拒绝继续退款流程（注意："不想要了"是退款诉求，不是拒绝）。
REFUSAL_RE = re.compile(r"(不退|先不退|不用退|算了|取消退款|暂时不退|再想想|不考虑)")


@dataclass
class TurnResult:
    trace_id: str = ""
    answer: str = ""
    intent: str = ""
    confidence: float = 0.0
    grounded: bool = False
    tools: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    decision: dict = field(default_factory=dict)
    latency: dict = field(default_factory=dict)
    cost: dict = field(default_factory=dict)
    grounded_violations: list = field(default_factory=list)
    error: str = ""
    # P1-2 工单回执：本轮注入对话的专员处理结果（坐席视图展示）。
    ticket_results: list = field(default_factory=list)
    # 转人工回流：本轮注入对话的坐席处理结果。
    handoff_results: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "answer": self.answer,
            "intent": self.intent,
            "confidence": round(self.confidence, 4),
            "grounded": self.grounded,
            "grounded_violations": self.grounded_violations,
            "evidence": self.evidence,
            "tools": [tool.get("name") for tool in self.tools],
            "decision": self.decision,
            "latency": self.latency,
            "cost": self.cost,
            "error": self.error,
            "ticket_results": self.ticket_results,
            "handoff_results": self.handoff_results,
        }


# 工具超时（全链路）：任何工具卡死都不能挂住整个事件循环和 SSE 流。
TOOL_TIMEOUT_S = 20.0


async def _run_tool(trace: TraceRecorder, tool, **kwargs) -> Any:
    started = time.perf_counter()
    try:
        result = await asyncio.wait_for(tool.execute(**kwargs), timeout=TOOL_TIMEOUT_S)
        status = "error" if getattr(result, "is_error", False) else "ok"
    except asyncio.TimeoutError:
        result = {
            "ok": False,
            "timeout": True,
            "message": f"工具 {tool.name} 执行超过 {TOOL_TIMEOUT_S:.0f}s，已中断；请勿用相同参数重试。",
        }
        status = "error"
    except Exception as exc:  # tool crashes must not kill the turn
        result = {"ok": False, "message": f"{type(exc).__name__}: {exc}"}
        status = "error"
    elapsed = int((time.perf_counter() - started) * 1000)
    trace.add_tool(tool.name, kwargs, result, latency_ms=elapsed, status=status)
    return result


def _parse(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    import json

    try:
        return json.loads(str(raw))
    except Exception:
        return {"raw": str(raw)}


def _evidence_from_trace(trace: TraceRecorder) -> list[str]:
    """评测口径：证据应是本轮真实召回的 doc_id，不是工具名。

    以前 result.evidence 恒等于工具名列表，导致 runner 里按 P-/FAQ- 过滤的
    evidence 断言永远为空。无检索命中时仍退回工具名，保持审计信息不丢失。
    工具结果里携带的政策编号（policy_ids，如 check_return_eligibility 的
    判定依据）同样算证据——那是系统真实依据的来源。
    """
    docs = [
        str(hit.get("doc_id") or "")
        for entry in trace.retrieval
        for hit in (entry.get("hits") or [])
        if hit.get("doc_id")
    ]
    docs += [
        ref
        for tool in trace.tools
        for ref in (tool.get("doc_refs") or [])
    ]
    # 去重保序
    seen: set[str] = set()
    ordered = [doc for doc in docs if not (doc in seen or seen.add(doc))]
    return ordered or [tool.get("name", "") for tool in trace.tools]


def _retrieve(
    trace: TraceRecorder,
    query: str,
    *,
    category: str | None = None,
    top_k: int = 5,
    enabled: bool = True,
) -> list[dict]:
    if not enabled or not _RETRIEVAL_ENABLED.get():
        trace.add_retrieval({"query": query, "hits": [], "candidates": 0, "rrf_k": 60})
        return []
    result = search(query, top_k=top_k, category=category)
    trace.add_retrieval(result.as_dict())
    return [hit.as_dict() for hit in result.hits]


def _shortlist_answer(decision: dict, shortlist: list[dict]) -> str:
    """Ask which order in plain text — no model, so the numbers stay exact.

    Letting an LLM re-type a shortlist is how two different orders end up
    sharing one order number in the reply; a template cannot make that mistake.
    """
    lines = [f"您好呀，我这边看到您有 {len(shortlist)} 笔订单，想查哪一笔，点一下就好："]
    for index, order in enumerate(shortlist, start=1):
        status = tasks.STATUS_LABELS.get(str(order.get("status")), str(order.get("status") or ""))
        label = f"{index}. {order['order_no']} · {order.get('product_name', '')} · {status}"
        lines.append(f"[{label}]({tasks.ORDER_PREFIX}{order['order_no']})")
    lines.append("直接把订单号发给我也可以～")
    lines.append(tasks.GENERAL_TOPIC_HINT)
    return "\n".join(lines)


def _check_grounded(answer: str, tool_payloads: list[tuple[str, Any]], hits: list[dict], intent: str) -> tuple[bool, list[str]]:
    """Reject answers that cite order numbers or amounts absent from evidence."""
    violations: list[str] = []
    evidence_text = " ".join(str(payload) for _, payload in tool_payloads) + " ".join(
        hit.get("chunk", "") for hit in hits
    )

    for order_no in set(ORDER_NO_RE.findall(answer)):
        if order_no not in evidence_text:
            violations.append(f"unknown_order_no:{order_no}")

    for typo_no in set(ORDER_NO_TYPO_RE.findall(answer)):
        violations.append(f"malformed_order_no:{typo_no}")

    for amount in AMOUNT_RE.findall(answer):
        token = str(amount).rstrip("0").rstrip(".")
        if token and token not in evidence_text and f"{amount}" not in evidence_text:
            normalized = amount.replace(".0", "")
            if normalized not in evidence_text:
                violations.append(f"unknown_amount:{amount}")

    policy_intents = {"refund_eligibility", "refund_progress", "policy_qa", "quality", "invoice"}
    if intent in policy_intents and not hits:
        # check_return_eligibility carries the policy verdict (rules + ids) in
        # its own result, so it satisfies the "policy needs a source" rule even
        # when the agent did not also call search_knowledge.
        if not any(
            name in {"check_return_eligibility", "create_refund", "start_flow"}
            for name, _ in tool_payloads
        ):
            # 两类工具都携带政策判定（资格核验，或执行退款时策略再次校验），
            # 都满足"政策答案要有来源"的要求。
            violations.append("policy_answer_without_retrieval")

    if intent in policy_intents and hits:
        # 知识可信：政策答案必须带上真实命中的 doc_id，防止"看起来有检索、
        # 实际上凭经验作答"或引用了没召回的条款。
        doc_ids = [str(hit.get("doc_id") or "") for hit in hits if hit.get("doc_id")]
        if doc_ids and not any(doc_id in answer for doc_id in doc_ids):
            violations.append("policy_answer_without_citation")

    grounded = not violations and bool(evidence_text.strip())
    return grounded, violations


async def handle_turn(
    message: str,
    *,
    session_id: str,
    chat_id: str = "",
    customer_id: str = "",
    phone: str = "",
    choice: str = "",
    allow_refund: bool = True,
    ablations: str | None = None,
    on_event: EventSink | None = None,
) -> TurnResult:
    """Handle one support turn.

    ``customer_id`` / ``phone`` identify who is asking (the console sends the
    former). Either may be empty: the session remembers the identity once it is
    known, so only the first turn needs it.

    ``ablations`` selects the evaluation configuration: ``A`` = no tools, no
    retrieval; ``B`` = tools, no retrieval; ``C`` = tools + retrieval (the
    shipped desk). Unknown values fall back to ``C`` so production callers need
    not know about the switch.

    ``on_event`` receives ``route`` / ``tool`` / ``retrieval`` / ``delta`` dicts
    as the turn advances; passing it also switches the composer to streaming.
    """
    tools_enabled, retrieval_enabled = _ablation_switches(ablations)
    tools_token = _TOOLS_ENABLED.set(tools_enabled)
    retrieval_token = _RETRIEVAL_ENABLED.set(retrieval_enabled)
    try:
        return await _turn(
            message, session_id=session_id, chat_id=chat_id,
            customer_id=customer_id, phone=phone, choice=choice,
            allow_refund=allow_refund, on_event=on_event,
        )
    finally:
        _TOOLS_ENABLED.reset(tools_token)
        _RETRIEVAL_ENABLED.reset(retrieval_token)


def _resume_pending_choice(message: str, routed, memory: customers.Memory):
    """Answer "第二个" as a continuation, not as a fresh (unanswerable) question.

    After the desk offers a shortlist, the natural reply is a bare ordinal, a
    product name, or an order number. Routed on its own, "第二个" is chitchat —
    the turn would lose the order the customer just picked. So a terse reply
    that maps onto the shortlist resumes the previous order-scoped intent with
    that order already filled in.
    """
    if len((message or "").strip()) > 12:
        return routed
    if memory.last_intent not in ORDER_SCOPED_INTENTS:
        return routed
    # 订单锁定后 shortlist 已清空（candidates=[]），此时短跟句锚定到
    # last_order_no——否则「那补发吧」这类跟句会彻底失去订单锚点。
    picked = (
        customers.pick_candidate(message, memory.candidates)
        if memory.candidates
        else ""
    ) or memory.last_order_no
    if not picked:
        return routed
    if routed.intent not in {"chitchat", memory.last_intent} and routed.confidence >= 0.7:
        return routed  # a genuinely new, confidently routed question
    from .router import RouteResult

    return RouteResult(
        memory.last_intent, max(routed.confidence, 0.9), "rule",
        {**routed.slots, "order_no": picked},
        reason="resume_pending_choice",
    )


async def _turn(
    message: str,
    *,
    session_id: str,
    chat_id: str = "",
    customer_id: str = "",
    phone: str = "",
    choice: str = "",
    allow_refund: bool = True,
    on_event: EventSink | None = None,
) -> TurnResult:
    from .router import route

    message = (message or "").strip()
    choice = (choice or "").strip()
    trace = TraceRecorder(session_id=session_id, user_input=message, chat_id=chat_id)
    result = TurnResult(trace_id=trace.trace_id)

    if not message and not choice:
        result.answer = "您好，请问有什么可以帮您？"
        trace.finish(result.answer, grounded=False)
        result.trace_id = trace.save()
        return result

    memory = customers.recall(session_id)
    # 「锚定到某笔订单」只能由订单线索产生：上轮选过的订单/候选，或本轮明说
    # 「我的订单/这笔订单」。登录身份只说明「你是谁」，不说明你在问哪笔订单——
    # 否则「定制商品能否退款」这类通用政策问句会被误解成订单范围问题。
    anchored = bool(
        memory.last_order_no or memory.candidates
        or _ORDER_REFERENCE_RE.search(message or "")
    )
    # Compare like with like: the console's single box may hold a phone, which
    # must not look like a new customer id on every turn.
    given_id = (customer_id or "").strip()
    given_phone = (phone or "").strip()
    if customers.looks_like_phone(given_id) and not given_phone:
        given_id, given_phone = "", given_id
    switched = bool(
        (given_phone and given_phone != memory.phone)
        or (given_id and given_id != memory.customer_id)
    )
    if choice and not tasks.is_order_choice(choice):
        # A clicked action ("申请退款" / "转人工") is a workflow step, not a
        # language problem: no router, no LLM in the loop.
        return await _choice_turn(
            trace, result, choice,
            session_id=session_id, memory=memory,
            customer_id=customer_id, phone=phone,
            allow_refund=allow_refund, on_event=on_event,
        )

    chosen_order = tasks.order_from_choice(choice)
    if chosen_order:
        # A clicked order answers the previous question: keep its intent, fill
        # the slot, skip the router entirely.
        from .router import RouteResult

        intent = memory.last_intent if memory.last_intent in ORDER_SCOPED_INTENTS else "order_status"
        routed = RouteResult(
            intent, 1.0, "choice", {"order_no": chosen_order}, reason="order_choice"
        )
    else:
        routed = route(message, anchored=anchored)
        if anchored and not switched:
            routed = _resume_pending_choice(message, routed, memory)
    graph = "task_graph." + routed.intent
    trace.set_route(routed, graph)
    result.intent = routed.intent
    result.confidence = routed.confidence
    trace.set_decision(
        tools_enabled=_TOOLS_ENABLED.get(),
        retrieval_enabled=_RETRIEVAL_ENABLED.get(),
    )
    _emit(on_event, "route", intent=routed.intent, confidence=round(routed.confidence, 4),
          method=routed.method, slots=routed.slots, graph=graph, trace_id=trace.trace_id)

    # Bind the identity for the session (and reset the previous customer's
    # shortlist when the caller switches people).
    if switched:
        customers.remember(
            session_id, customer_id=given_id, phone=given_phone,
            candidates=[], order_no="",
        )
    elif given_id or given_phone:
        customers.remember(session_id, customer_id=given_id, phone=given_phone)

    profile = None
    if given_id or given_phone:
        try:
            profile = customers.customer_profile(customer_id=given_id, phone=given_phone)
        except Exception:
            profile = None
    decision_customer = (profile or {}).get("customer") or {}

    # 一致性（读前校验）：档案来自数据库，用它订正会话记忆中的订单快照，
    # 覆盖"对话之外发生的退款/审批/后台改单"。
    reconciled = customers.reconcile_memory(session_id, profile)
    if reconciled:
        _emit(on_event, "memory_sync", phase="reconcile", orders=reconciled)

    orders = (profile or {}).get("orders") or []
    order_hint = (
        str(routed.slots.get("order_no") or "").upper()
        or (customers.pick_candidate(message, memory.candidates) if memory.candidates else "")
        or (memory.last_order_no if not switched else "")
    )

    # 两段式开场的第二步：客户刚点选了订单、还没有挂起的问题 → 确定性地问
    # "要解决什么"，并给出示例。只有点击选单会走到这里；直接打字提问不受影响。
    handled = False
    sig: dict = {}  # P2 客户信号（仅在进入 Agent 分支时填充）
    updates: list = []  # P1-2 工单回执（仅在进入 Agent 分支时填充）
    handoff_results: list = []  # 转人工回流（仅在进入 Agent 分支时填充）

    # P0 越权防护：消息里出现的任何订单号（含路由 slot、order_hint）都必须
    # 属于登录客户；不归属时在进入任何处理路径之前直接确定性回复「未找到」
    # ——不进模型链路、不调任何工具、不泄露订单的存在性与任何内容。
    # 只扫 order_hint 不够：路由没把订单号提为 slot 时（如「WA…订单退货」）
    # hint 为空，会掉进短名单分支照常运行。
    suspect_orders = sorted({
        *ORDER_NO_RE.findall(message or ""),
        *([order_hint] if order_hint else []),
    })
    if customer_id and suspect_orders:
        denied_orders = [
            no for no in suspect_orders
            if not customers.order_owned(no, customer_id)
        ]
        if denied_orders:
            handled = True
            customers.remember(session_id, order_no="", candidates=[])
            llm = LLMResult()
            answer = (
                "您好，我没有在您名下找到这笔订单哦。请核对一下订单号"
                "（可在「我的订单」页复制），或直接点下方选择要处理的订单～"
            )
            decision = {
                "customer": decision_customer, "order_no": denied_orders[0],
                "ownership_denied": True,
            }
            grounded, violations = True, []
            result.intent = "order_status"
            trace.set_decision(**decision)
            _emit(on_event, "delta", text=answer)

    if order_hint and not customer_id:
        # 未登录（历史会话/评测 harness）：无法校验归属，保持旧行为但记录标记。
        trace.set_decision(ownership_checked=False)

    if chosen_order and memory.last_intent not in ORDER_SCOPED_INTENTS:
        match = next((o for o in orders if o.get("order_no") == chosen_order), None)
        if match is not None:
            handled = True
            customers.remember(
                session_id, order_no=chosen_order, intent="order_status", candidates=[],
            )
            llm = LLMResult()
            answer = tasks.ask_what_next(match)
            decision = {"customer": decision_customer, "order_no": chosen_order, "step": "need_question"}
            grounded, violations = True, []
            result.intent = "order_status"
            trace.set_decision(**decision)
            _emit(on_event, "delta", text=answer)

    # 确定性快捷路径由 playbook 配置定义（状态、命中词、排除词），命中即在
    # 流程引擎里一步到位：0 token、无需二次确认、可审计，模型不参与判断。
    fast_path = None
    if not handled and not choice and order_hint:
        fast_path = playbook.match_fast_path(
            kind="refund", intent=routed.intent, message=message,
            facts=flows.order_facts(order_hint),
        )
    if fast_path:
        handled = True
        customers.remember(session_id, order_no=order_hint)
        flow = await flows.start(
            kind="refund", session_id=session_id, order_no=order_hint,
            payload={"reason": fast_path["id"]}, on_event=on_event, confirmed=True,
            customer_id=customer_id,
        )
        llm = LLMResult()
        answer = flow["answer"]
        decision = {**flow.get("decision", {}), "customer": decision_customer, "fast_path": fast_path["id"]}
        grounded, violations = True, []
        result.intent = "refund_eligibility"
        trace.set_decision(**decision)
        _emit(on_event, "delta", text=answer)

    # 平台定位：挂起的补发诉求，若客户跟句选了「补发路径」（如「那补发吧」），
    # 确定性走「商家引导 + 介入登记」，0 token、与点击路径同责，不下补发单。
    prev_pending = dict(memory.pending_decision or {})
    if not handled and not choice and prev_pending.get("order_no") and message \
            and len(message) <= 12 and any(w in message for w in ("补发", "换发")):
        handled = True
        customers.remember(session_id, pending_decision={})
        pending_order = str(prev_pending["order_no"]).upper()
        flow = await flows.start(
            kind="ticket", session_id=session_id, order_no=pending_order,
            payload={
                "category": "quality", "priority": "high",
                "reason": "缺件/漏发诉求：已引导联系商家，商家48小时未响应平台介入跟进",
            },
            on_event=on_event, customer_id=customer_id,
        )
        llm = LLMResult()
        ticket_no_pending = str(flow.get("decision", {}).get("ticket_no") or "")
        answer = (
            "补发、换发由商家负责履约，最快的路径是联系商家客服（订单详情页可直达商家客服）。"
            + (
                f"我已同步把您的诉求和订单信息登记为平台介入记录（单号 {ticket_no_pending}），"
                if ticket_no_pending else "我已同步登记您的诉求，"
            )
            + "商家 48 小时内没有给您解决的话，回来点「申请平台介入」，我们核实后会直接跟进；"
            "商家同意补发后运费由商家承担，您不用付任何费用～"
        )
        decision = {
            "customer": decision_customer, "order_no": pending_order,
            "ticket_no": ticket_no_pending, "intervention_created": True,
        }
        grounded, violations = True, []
        result.intent = "quality"
        trace.set_decision(**decision)
        _emit(on_event, "delta", text=answer)

    # 订单范围的问题且尚未锁定订单时，一律列出可点击的订单：一单也不默认
    # 选定，模板保证订单号准确（模型不允许重打订单号）。非订单范围的问题
    # 不会进这个分支，直接交给 Agent 按知识库回答。
    # 例外：通用政策问句（「退款一般多久到账」）不需要锁单，直接按知识库答。
    from .router import _looks_like_policy_question
    if (
        not handled and routed.intent in ORDER_SCOPED_INTENTS
        and not order_hint and len(orders) >= 1
        and not _looks_like_policy_question(message)
    ):
        shortlist = [
            {
                "order_no": o["order_no"],
                "customer_id": o.get("customer_id", ""),
                "product_name": o.get("product_name", ""),
                "status": o.get("status", ""),
                "customer_name": o.get("customer_name", ""),
            }
            for o in orders
        ]
        customers.remember(session_id, intent=routed.intent, candidates=shortlist)
        decision: dict = {"customer": decision_customer, "pending_order_choice": shortlist}
        options = tasks.next_options(decision)
        if options:
            decision["options"] = options
        trace.set_decision(**decision)
        llm = LLMResult()
        answer = _shortlist_answer(decision, shortlist)
        grounded, violations = True, []
        result.intent = routed.intent
        _emit(on_event, "delta", text=answer)
    elif not handled:
        # Everything else is the agent's to decide: which tools to call, in what
        # order, whether to ask or answer. The runtime only executes and gates.
        # P2 客户信号：不满 / 重复诉求的确定性检测（零模型、可审计）。
        sig = signals.detect(message, memory.history)
        # P1-2 工单回写：本会话名下工单若有新回执，本轮主动唤醒对话。
        updates = customers.pending_ticket_results(session_id)
        if updates:
            _emit(on_event, "ticket_result", items=updates)
        # 转人工回流：坐席处理完的转接单结果，本轮主动唤醒对话。
        handoff_results = escalation.pending_handoff_results(session_id)
        if handoff_results:
            _emit(on_event, "handoff_result", items=handoff_results)
        # 挂起诉求消费：上一轮「缺件，补发还是退款」悬而未决，本轮跟句直接
        # 命中选择，不再依赖逐字记忆或模型猜测。
        pending_decision: dict = dict(memory.pending_decision or {})
        chosen = ""
        if pending_decision.get("order_no") and message:
            if len(message) <= 12 and any(w in message for w in ("算了", "先不", "不用", "再说", "不弄")):
                customers.remember(session_id, pending_decision={})
                pending_decision = {}
            else:
                if any(w in message for w in ("补发", "换发")):
                    # 平台定位：补发诉求走「商家履约引导 + 平台介入登记」，不下补发单。
                    chosen = "intervene"
                elif any(w in message for w in ("退款", "退钱", "退货", "退吧")):
                    chosen = "refund"
                if chosen:
                    pending_decision = {**pending_decision, "chosen": chosen}
        pending = memory.pending_refund or {}
        unlocked = ""
        if pending.get("order_no") and message:
            if REFUSAL_RE.search(message):
                # 用户拒绝：撤销待确认报价，本轮不走退款执行。
                customers.remember(session_id, pending_refund={})
            else:
                # 文字确认与点击同权：会话内已有待确认报价，解锁该订单的退款
                # 门禁，由模型判断本轮话语是否构成有效同意。
                unlocked = str(pending["order_no"])
        from queryweave.agent.tools.customer_service import _MERCHANT_FAULT_RE, refund_confirmation

        run_kwargs = dict(
            trace=trace,
            message=message,
            history=memory.history,
            profile=profile,
            on_event=on_event,
            intent_hint=routed.intent,
            session_id=session_id,
            checkpoint=customers.load_checkpoint(session_id),
            pending_refund=pending or None,
            summary=memory.summary or None,
            signals=sig,
            ticket_updates=updates,
            pending_decision=pending_decision or None,
            customer_id=customer_id,
            handoff_results=handoff_results,
        )
        if unlocked:
            with refund_confirmation(unlocked):
                outcome = await agent_loop.run_agent(**run_kwargs)
        else:
            outcome = await agent_loop.run_agent(**run_kwargs)
        llm = outcome.llm
        answer = outcome.answer
        decision = outcome.decision
        if decision_customer:
            decision.setdefault("customer", decision_customer)
        if decision.get("order_no"):
            customers.remember(
                session_id, order_no=decision["order_no"], candidates=[], intent=outcome.intent,
            )
        # 待确认退款的生命周期：退款成功即撤销报价；已核验且可退时挂起报价，
        # 下一轮用户的文字确认即可触发执行。
        if decision.get("refund_created"):
            customers.remember(session_id, pending_refund={})
        elif decision.get("allowed") and decision.get("order_no"):
            customers.remember(
                session_id,
                pending_refund={
                    "order_no": decision["order_no"],
                    "amount_yuan": decision.get("refund_amount"),
                },
            )
        # 挂起诉求生命周期（缺件：补发还是退款）：
        # 已做出选择  -> 清掉（履约各走各的确定性出口：退款 pending_refund、补发工单）；
        # 有产出     -> 清掉；
        # 新缺件诉求 -> 挂起，并把「确认补发 / 改为退款」作为下一步选项。
        if chosen:
            customers.remember(session_id, pending_decision={})
            pending_decision = {}
        elif decision.get("refund_created") or decision.get("ticket_no"):
            customers.remember(session_id, pending_decision={})
            pending_decision = {}
        elif _MISSING_CLAIM_RE.search(
            # 缺件诉求可能在点击选单的上一轮表达（choice 轮 message 为空）：
            # 本轮没有输入文本时回看上一条用户消息，挂起不能因为"点了单"而丢失。
            message or next(
                (str(item.get("content") or "") for item in reversed(memory.history or [])
                 if item.get("role") == "user"),
                "",
            )
        ) and decision.get("order_no"):
            pending_decision = {
                "order_no": decision["order_no"],
                "issue": "missing_item",
                "options": ["resend", "refund"],
                "asked_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            customers.remember(session_id, pending_decision=dict(pending_decision))
            decision["pending_decision"] = dict(pending_decision)
            if decision_customer.get("customer_id"):
                customers.record_fact(
                    decision_customer["customer_id"], kind="issue",
                    fact=f"订单 {decision['order_no']} 反馈漏发/缺件，诉求补发或退款（未定）",
                    session_id=session_id,
                )
        if pending_decision:
            decision["pending_decision"] = dict(pending_decision)
        # 查件状态由运行时直接核对，不依赖模型是否调用了 query_investigation：
        # 选项与条件承诺背书都由事实决定，而不是由模型的行为决定。
        lookup_order = str(decision.get("order_no") or order_hint or "").upper()
        if lookup_order and not decision.get("investigation"):
            case = fulfillment.get_case(order_no=lookup_order)
            if case:
                decision["investigation"] = case
        options = tasks.next_options(decision, order_no=str(decision.get("order_no") or ""))
        # 条件已成立（承运商确认丢件）：确定性履约选项必须在，不能被转人工覆盖。
        if (decision.get("investigation") or {}).get("status") == "confirmed_lost":
            if not any(o["id"].startswith(f"{tasks.ACT_PREFIX}lost_") for o in options):
                options = [
                    tasks.option(f"{tasks.ACT_PREFIX}lost_refund", "办理全额退款并补偿"),
                    tasks.option(f"{tasks.ACT_PREFIX}lost_resend", "补发一台新的"),
                    *options,
                ]
        # P2 主动接管：强不满 / 重复诉求 → 确定性自动转人工（不再只是给选项）；
        # 模型本轮已用 transfer_human 转接（decision.handoff_no）时不重复开单。
        if sig.get("suggest_human"):
            decision["suggest_human"] = True
            if not decision.get("handoff_no"):
                handoff = escalation.open_handoff(
                    session_id=session_id,
                    customer_id=str(((decision or {}).get("customer") or {}).get("customer_id") or customer_id),
                    order_no=str(decision.get("order_no") or ""),
                    mode="takeover",
                    reason="客户明显不满，主动转人工" if sig.get("dissatisfied") else "同一问题反复多轮，主动转人工",
                    package=escalation.build_package(
                        session_id=session_id,
                        order_no=str(decision.get("order_no") or ""),
                        summary=f"客户诉求：{message}",
                        actions=[tool.get("name", "") for tool in trace.tools],
                        signals={
                            key: sig.get(key)
                            for key in ("dissatisfied", "repeat", "repeat_count")
                        },
                    ),
                )
                if handoff.get("ok"):
                    decision["handoff_no"] = handoff["handoff_no"]
                    decision["handoff_mode"] = "takeover"
                    answer = (
                        f"{answer}\n\n已经为您转接人工专员（单号 {handoff['handoff_no']}），"
                        "本次沟通记录会一并带给坐席，您不用重新描述；坐席处理完会第一时间同步结果。"
                    )
                    # 平台补偿入口：服务不满场景按情况补券（资格在点击时确定性判定）。
                    options.insert(0, tasks.option(f"{tasks.ACT_PREFIX}coupon", "申请平台补偿券"))
            elif not any(o.get("id") == f"{tasks.ACT_PREFIX}ticket" for o in options):
                options.insert(0, tasks.option(f"{tasks.ACT_PREFIX}ticket", "人工进度与凭证"))
        decision["signals"] = {
            "dissatisfied": sig.get("dissatisfied", False),
            "repeat": sig.get("repeat", False),
            "repeat_count": sig.get("repeat_count", 0),
        }
        if options:
            decision["options"] = options
            # 交互内嵌进对话文字（参考淘宝客服）：关键动作节点才出现快捷操作，
            # 形式是文字超链接而不是按钮框。
            actionable = [o for o in options if o["id"] != f"{tasks.ACT_PREFIX}done"]
            if actionable and (
                decision.get("refund_no")
                or decision.get("ticket_no")
                or (
                    decision.get("allowed") is not None
                    and any(word in answer for word in ("确认", "是否办理", "是否现在"))
                )
            ):
                links = " ".join(f"[{o['label']}]({o['id']})" for o in actionable)
                answer = f"{answer}\n\n快捷操作：{links}"
        trace.set_decision(**decision)
        grounded, violations = outcome.grounded, outcome.violations
        # 意图以确定性路由为准：规则命中（rule 且置信度足够）时不被 Agent 的
        # 工具推断覆盖——模型多调一个 query_logistics 不该把「查订单」改成
        # 「查物流」，发票/地址/订单状态类用例此前全部因此误判。
        result.intent = (
            routed.intent
            if routed.method == "rule" and routed.confidence >= 0.6
            else outcome.intent
        )
        if llm.error:
            result.error = llm.error
        # 正文已随流式增量推送（delta 事件），这里不再整段重发。

    customers.append_history(session_id, role="user", content=message)
    customers.append_history(session_id, role="assistant", content=answer)
    # 长对话压缩：把本轮折进结构化案件摘要（逐字窗口之外的上下文来源）。
    customers.fold_summary(
        session_id,
        intent=result.intent,
        order_no=str((decision or {}).get("order_no") or ""),
        actions=[tool.get("name", "") for tool in trace.tools],
    )
    if decision is not None:
        decision["summary"] = customers.recall(session_id).summary

    # P1-1 承诺台账：回复里说出口的时效承诺全部落库，可催办可评测。
    order_no_now = str((decision or {}).get("order_no") or "")
    customer_id_now = str(((decision or {}).get("customer") or {}).get("customer_id") or "")
    recorded = commitments.record(
        answer,
        order_no=order_no_now,
        customer_id=customer_id_now,
        session_id=session_id,
    )
    if recorded:
        decision["commitments"] = recorded

    # P1-1 跨会话画像：值得长期记住的事实按 customer_id 落库。
    sig_any = sig
    if customer_id_now and (sig_any.get("strong") or sig_any.get("suggest_human")):
        customers.record_fact(
            customer_id_now, kind="complaint",
            fact=f"表达强烈不满（疑似投诉倾向），涉及订单 {order_no_now or '未指明'}",
            session_id=session_id,
        )
    if customer_id_now and (decision or {}).get("refund_no"):
        customers.record_fact(
            customer_id_now, kind="action",
            fact=f"对订单 {order_no_now} 发起退款 {decision['refund_no']}",
            session_id=session_id,
        )
    if customer_id_now and (decision or {}).get("ticket_no"):
        customers.record_fact(
            customer_id_now, kind="action",
            fact=f"对订单 {order_no_now or '未指明'} 创建工单 {decision['ticket_no']}",
            session_id=session_id,
        )

    if (decision or {}).get("handoff_no") and not handoff_results:
        _emit(
            on_event, "handoff",
            handoff_no=decision["handoff_no"], mode=decision.get("handoff_mode", ""),
        )
    _emit(on_event, "answer", text=answer, grounded=grounded, violations=violations)

    # 后置字段（options/summary/commitments/fact_guard/data_contract）在分支内的
    # set_decision 之后才产生，收尾再同步一次，保证审计与前端拿到完整决策。
    if decision is not None:
        trace.set_decision(**decision)
    trace.finish(answer, grounded=grounded, llm=llm)
    trace.recovery = {
        "checkpoint_phase": "final_response",
        "replayed": False,
        "tool_calls": len(trace.tools),
    }

    # 输出前置守卫：没有单据背书的补偿/补发/退款断言，一律改写成条件化措辞。
    # 这是「模型说了但系统没做」这类上线事故的最后一道闸。
    investigation = (decision or {}).get("investigation") or {}
    guard_order = str((decision or {}).get("order_no") or order_hint or "").upper()
    if not investigation and guard_order:
        investigation = fulfillment.get_case(order_no=guard_order) or {}
        if investigation and decision is not None:
            decision["investigation"] = investigation
    backed = bool(
        (decision or {}).get("refund_no")
        or (decision or {}).get("ticket_no")
        or (decision or {}).get("fulfillment_no")
        or investigation.get("status") == "confirmed_lost"
    )
    executed = bool(
        (decision or {}).get("refund_no")
        or (decision or {}).get("ticket_no")
        or (decision or {}).get("fulfillment_no")
    )
    if guard_order and not executed:
        # 存量退款单在册：报告「退款正在处理中」是对既有事实的陈述，
        # 不是本轮新办理——守卫不得把它改写成「还没有实际办理」。
        try:
            from .db import session_scope as _scope
            from .models import Refund as _Refund
            from sqlalchemy import select as _select

            with _scope() as session:
                existing = session.scalar(
                    _select(_Refund).where(_Refund.order_no == guard_order)
                )
        except Exception:
            existing = None
        if existing is not None:
            executed = True
    guard = contracts.guard_answer(
        answer, backed=backed, executed=executed, context=result.intent,
    )
    if not guard["ok"]:
        answer = guard["answer"]
        violations = [*violations, *[f"条件性承诺改写：{v}" for v in guard["violations"]]]
        if decision is not None:
            decision["fact_guard"] = guard["violations"]
        _emit(on_event, "fact_guard", items=guard["violations"])
    # 事实来源透传：agent_loop 已从工具原始结果里带上 facts/diagnostics，
    # trace.tools 只有摘要字符串，这里只补守卫标记，不覆盖来源。
    if decision is not None:
        contract = dict(decision.get("data_contract") or {})
        contract.setdefault("facts", [])
        contract.setdefault("diagnostics", {})
        contract["guard_applied"] = not guard["ok"]
        decision["data_contract"] = contract
    result.answer = answer
    result.grounded = grounded
    result.grounded_violations = violations
    result.tools = trace.tools
    result.evidence = _evidence_from_trace(trace)
    result.decision = decision
    result.ticket_results = updates
    result.handoff_results = handoff_results
    result.latency = trace.latency
    result.cost = trace.cost
    result.trace_id = trace.save()
    return result


async def open_session(
    *,
    session_id: str,
    customer_id: str = "",
    phone: str = "",
    chat_id: str = "",
    on_event: EventSink | None = None,
) -> TurnResult:
    """Load the customer's case *before* they type anything.

    A real desk pulls the account up while the customer is still being connected:
    orders, open refunds, tickets, and the two or three things that need a
    decision. Nothing here is generated — the greeting is built from the tool
    payload, and the buttons come from that same payload, so the first thing on
    screen is already true.
    """
    from queryweave.agent.tools.customer_service import CustomerProfileTool

    from .router import RouteResult

    trace = TraceRecorder(session_id=session_id, user_input="<会话开始：加载客户档案>", chat_id=chat_id)
    result = TurnResult(trace_id=trace.trace_id)

    raw_id = (customer_id or "").strip()
    raw_phone = (phone or "").strip()
    if customers.looks_like_phone(raw_id) and not raw_phone:
        raw_id, raw_phone = "", raw_id

    routed = RouteResult("session_open", 1.0, "workflow", {}, reason="session_open")
    trace.set_route(routed, "task_open")
    _emit(on_event, "route", intent="session_open", confidence=1.0, method="workflow",
          slots={}, graph="task_open", trace_id=trace.trace_id)

    profile: dict = {}
    if raw_id or raw_phone:
        _emit(on_event, "tool", phase="start", name="customer_profile")
        profile = _parse(
            await _run_tool(trace, CustomerProfileTool(), customer_id=raw_id, phone=raw_phone)
        )
        recorded = trace.tools[-1] if trace.tools else {}
        _emit(on_event, "tool", phase="end", name="customer_profile",
              status=recorded.get("status", "ok"), latency_ms=recorded.get("latency_ms", 0))

    if not profile.get("known"):
        answer = "请先在左上方选择客户，我再把订单和售后记录调出来。"
        decision: dict = {"opened": False, "message": "unknown_customer"}
        options: list[dict] = []
    else:
        custom = profile.get("customer") or {}
        customers.remember(
            session_id,
            customer_id=str(custom.get("customer_id") or ""),
            phone="",  # masked in the payload; keep whatever the caller supplied
            intent="",
            order_no="",
            candidates=[
                {
                    "order_no": order.get("order_no", ""),
                    "customer_id": order.get("customer_id", ""),
                    "customer_name": order.get("customer_name", ""),
                    "product_name": order.get("product_name", ""),
                    "status": order.get("status", ""),
                }
                for order in (profile.get("orders") or [])[:5]
            ],
        )
        if raw_phone:
            customers.remember(session_id, phone=raw_phone)
        answer = tasks.opening_answer(profile)
        decision = {
            "opened": True,
            "customer": custom,
            "attention": profile.get("attention") or [],
            "order_count": len(profile.get("orders") or []),
        }

    _emit(on_event, "delta", text=answer)
    _emit(on_event, "answer", text=answer, grounded=bool(profile.get("known")), violations=[])
    customers.append_history(session_id, role="assistant", content=answer)
    trace.set_decision(**decision)
    trace.finish(answer, grounded=bool(profile.get("known")))

    result.intent = "session_open"
    result.confidence = 1.0
    result.answer = answer
    result.grounded = bool(profile.get("known"))
    result.tools = trace.tools
    result.evidence = _evidence_from_trace(trace)
    result.decision = decision
    result.latency = trace.latency
    result.cost = trace.cost
    result.trace_id = trace.save()
    return result


async def _choice_turn(
    trace: TraceRecorder,
    result: TurnResult,
    choice: str,
    *,
    session_id: str,
    memory: customers.Memory,
    customer_id: str = "",
    phone: str = "",
    allow_refund: bool,
    on_event: EventSink | None,
) -> TurnResult:
    """Run one clicked option through the workflow, with no model in the loop.

    Clicking is a promise: the same id always takes the same path, and the text
    the customer sees is built from tool payloads only. 写操作（退款/工单）统一
    交给确定性流程引擎，点击路径与 Agent 路径共用同一套步骤和审计。
    """
    from . import flows, playbook
    from .router import RouteResult

    choice, choice_order = tasks.split_choice(choice)
    order_no = choice_order or memory.last_order_no
    raw_id = (customer_id or "").strip()
    raw_phone = (phone or "").strip()
    if customers.looks_like_phone(raw_id) and not raw_phone:
        raw_id, raw_phone = "", raw_id
    if raw_id or raw_phone:
        customers.remember(session_id, customer_id=raw_id, phone=raw_phone)
    caller_id = raw_id or memory.customer_id
    caller_phone = raw_phone or memory.phone

    who = None
    if caller_id or caller_phone:
        try:
            who = customers.resolve_identity(customer_id=caller_id, phone=caller_phone)
        except Exception:
            who = None
    known = who if who is not None and who.known else None
    customer_name = (known.customer_name if known else "") or memory.customer_name

    async def call(name: str, tool, **kwargs) -> dict:
        if not _TOOLS_ENABLED.get():
            return {}
        _emit(on_event, "tool", phase="start", name=name)
        data = _parse(await _run_tool(trace, tool, **kwargs))
        recorded = trace.tools[-1] if trace.tools else {}
        _emit(on_event, "tool", phase="end", name=name,
              status=recorded.get("status", "ok"),
              latency_ms=recorded.get("latency_ms", 0))
        return data

    def retrieve(query: str, category: str | None = None) -> list[dict]:
        found = _retrieve(trace, query, category=category)
        _emit(on_event, "retrieval", query=query, category=category or "",
              hits=[hit["doc_id"] for hit in found])
        return found

    def finish(answer: str, intent: str, decision: dict, options: list[dict]) -> TurnResult:
        if known is not None:
            decision.setdefault("customer", known.as_dict())
        if order_no:
            decision.setdefault("order_no", order_no)
        if options:
            decision["options"] = options
            actionable = [o for o in options if o["id"] != f"{tasks.ACT_PREFIX}done"]
            if actionable:
                links = " ".join(f"[{o['label']}]({o['id']})" for o in actionable)
                answer = f"{answer}\n\n快捷操作：{links}"
        customers.remember(session_id, intent=intent)
        if order_no:
            # Remembered so the next click (确认退款/转人工) keeps the same order.
            customers.remember(session_id, order_no=order_no)
        # 点击路径的待确认退款生命周期与文字确认共用一套状态。
        if decision.get("refund_no"):
            # 退款落地：挂起诉求（缺件二选一）一并了结。
            customers.remember(session_id, pending_refund={}, pending_decision={})
        elif decision.get("allowed") and order_no:
            customers.remember(
                session_id,
                pending_refund={"order_no": order_no, "amount_yuan": decision.get("refund_amount")},
            )
        customers.fold_summary(
            session_id, intent=intent, order_no=order_no,
            actions=[tool.get("name", "") for tool in trace.tools],
        )

        routed = RouteResult(
            intent, 1.0, "choice", {"order_no": order_no} if order_no else {}, reason="choice"
        )
        trace.set_route(routed, "task_choice." + choice)
        trace.set_decision(**decision)
        _emit(on_event, "route", intent=intent, confidence=1.0, method="choice",
              slots=routed.slots, graph="task_choice." + choice, trace_id=trace.trace_id)
        _emit(on_event, "delta", text=answer)
        _emit(on_event, "answer", text=answer, grounded=True, violations=[])

        trace.finish(answer, grounded=True)
        trace.recovery = {
            "checkpoint_phase": "workflow_choice",
            "replayed": False,
            "tool_calls": len(trace.tools),
        }

        customers.append_history(session_id, role="user", content=choice)
        customers.append_history(session_id, role="assistant", content=answer)

        result.intent = intent
        result.confidence = 1.0
        result.answer = answer
        result.grounded = True
        result.tools = trace.tools
        result.evidence = _evidence_from_trace(trace)
        result.decision = decision
        result.latency = trace.latency
        result.cost = trace.cost
        result.trace_id = trace.save()
        return result

    if not order_no and known is not None:
        # 点击动作到达但尚未选过订单：一单也不默认锁定，与多单一视同仁地
        # 列出可点击订单，客户点选后再继续原动作。
        try:
            theirs = customers.recent_orders(
                customer_id=known.customer_id, phone=known.phone
            )
        except Exception:
            theirs = []
        if theirs:
            decision = {"customer": known.as_dict(), "pending_order_choice": theirs}
            customers.remember(session_id, candidates=theirs, order_no="", intent="")
            return finish(
                _shortlist_answer(decision, theirs),
                "order_status", decision, [],
            )

    # 确定性流程入口：步骤可见、可中断、可审批、可审计，模型无法绕过。
    action_key = choice.strip().lower()
    if action_key in {f"{tasks.ACT_PREFIX}lost_refund", f"{tasks.ACT_PREFIX}lost_resend"}:
        # 查件确认丢件后的资金动作：只走履约单据，模型不参与执行。
        case = fulfillment.get_case(order_no=order_no) if order_no else None
        if not case or case["status"] != "confirmed_lost":
            return finish(
                "这笔查件还没收到承运商确认，暂时不能办理补发或退款，等回复后我马上帮您办～",
                "logistics", {"choice": choice}, [],
            )
        resolution = "refund" if action_key.endswith("lost_refund") else "resend"
        amount = int((flows.order_facts(order_no) or {}).get("amount_cents") or 0)
        out = fulfillment.resolve_case(case["case_no"], resolution, amount_cents=amount)
        if out.get("ok"):
            record = out["fulfillment"]
            tail = (
                "退款按原路退回；确认丢件的补偿券也已一并登记，可在订单里查看～"
                if resolution == "refund" else
                "新的商品会尽快安排发出，运费由我们承担～"
            )
            return finish(
                f"承运商已确认丢件（查件单 {case['case_no']}），已经帮您办好了："
                f"履约单号 {record['fulfillment_no']}（{record['status']}）。{tail}",
                "logistics",
                {"choice": choice, "investigation": case,
                 "fulfillment_no": record["fulfillment_no"], "resolution": resolution},
                [],
            )
        if out.get("duplicate_claim"):
            return finish(
                "这笔订单已经办过补发或退款啦，不会重复办理～有需要我帮您查一下之前的单据进度。",
                "logistics", {"choice": choice, "duplicate_claim": True}, [],
            )
        return finish(
            "提交时外部系统暂时没确认，单据已保留，我帮您转人工跟进，不会重复扣款～",
            "logistics", {"choice": choice, "fulfillment_failed": True}, [],
        )
    if action_key == f"{tasks.ACT_PREFIX}refund":
        facts = flows.order_facts(order_no)
        fast_path = playbook.fast_path_for("refund", str(facts.get("status") or ""))
        if fast_path:
            # 命中配置里的极速路径：点击即为确认，不再二次确认、无需审批。
            flow = await flows.start(
                kind=fast_path["kind"], session_id=session_id, order_no=order_no,
                payload={"reason": fast_path["id"]}, on_event=on_event, confirmed=True,
                customer_id=customer_id,
            )
            return finish(
                flow["answer"], "refund_eligibility",
                {**flow.get("decision", {}), "choice": choice, "fast_path": fast_path["id"]},
                flow.get("options", []),
            )

    if action_key == f"{tasks.ACT_PREFIX}refund_confirm" and allow_refund:
        flow = await flows.start(
            kind="refund", session_id=session_id, order_no=order_no,
            payload={"reason": "no_reason"}, on_event=on_event, confirmed=True,
            customer_id=customer_id,
        )
        return finish(
            flow["answer"], "refund_eligibility",
            {**flow.get("decision", {}), "choice": choice},
            flow.get("options", []),
        )
    if action_key == f"{tasks.ACT_PREFIX}intervene":
        # 平台定位：缺件的补发/换发是商家履约责任。平台登记介入记录并引导
        # 客户先联系商家；商家 48 小时未响应，平台核实后跟进。0 token、可审计。
        flow = await flows.start(
            kind="ticket", session_id=session_id, order_no=order_no,
            payload={
                "category": "quality",
                "priority": "high",
                "reason": "缺件/漏发/错发：已引导联系商家客服，商家48小时未响应平台介入跟进",
            },
            on_event=on_event, customer_id=customer_id,
        )
        customers.remember(session_id, pending_decision={})
        decision = {**flow.get("decision", {}), "choice": choice, "intervention_created": True}
        ticket_no = str(flow.get("decision", {}).get("ticket_no") or "")
        answer = (
            "补发、换发由商家负责履约，最快的路径是联系商家客服（订单详情页可直达商家客服）。"
            + (f"我已同步把您的诉求和订单信息登记为平台介入记录（单号 {ticket_no}），" if ticket_no else "我已同步登记您的诉求，")
            + "商家 48 小时内没有给您解决的话，回来点「申请平台介入」，我们核实后会直接跟进；"
            "商家同意补发后运费也由商家承担，您不用付任何费用～"
        )
        # 「48 小时未响应可介入」是承诺，进台账（点击路径与 Agent 路径同责）。
        recorded = commitments.record(
            answer, order_no=order_no,
            customer_id=(known.customer_id if known else ""), session_id=session_id,
        )
        if recorded:
            decision["commitments"] = recorded
        return finish(
            answer, "quality",
            decision,
            flow.get("options", []),
        )
    if action_key == f"{tasks.ACT_PREFIX}coupon":
        # 平台补偿：服务不满时按情况补券。物流异常在册（查件单）→ 10 元无门槛券
        # 幂等发放；无异常在册 → 登记反馈交专员裁量，不空口承诺。
        if not order_no:
            return finish(
                "先帮我确认一下是哪笔订单哦，您可以在上方订单里点选～",
                "escalation", {"choice": choice}, [],
            )
        case = fulfillment.get_case(order_no=order_no)
        if not case:
            flow = await flows.start(
                kind="ticket", session_id=session_id, order_no=order_no,
                payload={
                    "category": "complaint", "priority": "high",
                    "reason": "服务不满申请补偿：物流无异常在册，专员裁量确认",
                },
                on_event=on_event, customer_id=customer_id,
            )
            return finish(
                "您的感受我很理解。这笔订单暂时不在平台自动补偿范围内（物流无异常在册），"
                f"我已把反馈登记给专员复核（单号 {flow.get('decision', {}).get('ticket_no') or ''}），会有专人联系您～",
                "escalation",
                {**flow.get("decision", {}), "choice": choice},
                flow.get("options", []),
            )
        out = fulfillment.submit(kind="coupon", order_no=order_no, amount_cents=1000)
        if out.get("ok") and not out.get("replayed"):
            fno = out["fulfillment"]["fulfillment_no"]
            answer = (
                "很抱歉这次体验不好。平台补偿的 10 元无门槛券已经发放到您的账户"
                f"（单号 {fno}），下单时可以直接抵扣。"
            )
            decision = {"choice": choice, "coupon_fulfillment_no": fno, "order_no": order_no}
        elif out.get("replayed"):
            answer = "这笔订单的补偿券之前已经发过啦，不会重复发放，可以在账户里查收～"
            decision = {"choice": choice, "order_no": order_no, "duplicate": True}
        else:
            return finish(
                "补偿券发放时外部系统没确认成功，先帮您记录了，系统会自动重试，或专员稍后会联系您～",
                "escalation", {"choice": choice}, [],
            )
        recorded = commitments.record(
            answer, order_no=order_no,
            customer_id=(known.customer_id if known else ""), session_id=session_id,
        )
        if recorded:
            decision["commitments"] = recorded
        return finish(
            answer, "escalation",
            decision,
            [tasks.option(f"{tasks.ACT_PREFIX}done", "好的，谢谢你")],
        )
    if action_key in {f"{tasks.ACT_PREFIX}ticket", f"{tasks.ACT_PREFIX}quality"}:
        category = "quality" if action_key.endswith("quality") else "other"
        flow = await flows.start(
            kind="ticket", session_id=session_id, order_no=order_no,
            payload={
                "category": category,
                "reason": "客户反馈商品质量问题，需售后核实" if category == "quality" else "客户要求人工介入",
                "priority": "high",
            },
            on_event=on_event, customer_id=customer_id,
        )
        return finish(
            flow["answer"], "quality" if category == "quality" else "escalation",
            {**flow.get("decision", {}), "choice": choice},
            flow.get("options", []),
        )

    outcome = await tasks.run_choice(
        choice,
        order_no=order_no,
        customer_name=customer_name,
        call=call,
        retrieve=retrieve,
        allow_refund=allow_refund,
    )

    if outcome is None:
        return finish(
            "这个选项已经过期了，您直接说要做什么就行。",
            "chitchat", {"choice": choice, "stale_choice": True}, [],
        )
    return finish(
        outcome.answer,
        outcome.intent,
        {**outcome.decision, "choice": choice},
        outcome.options,
    )
