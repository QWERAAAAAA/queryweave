"""Tool-using agent loop: the model decides which tools to call, the runtime obeys.

This is the part that was missing. The desk used to route to a fixed graph
branch and let the model only write the final sentence — a classifier with a
voice, not an agent. Here the model is handed the tool schemas and the
conversation, and it chooses: look up the order, check eligibility, search the
knowledge base, ask the user, escalate. The runtime executes the calls, feeds
the results back, and lets it continue until it can answer.

The boundary with the runtime is deliberate:

- read tools (orders, logistics, eligibility, knowledge, playbook catalog) —
  the agent calls freely;
- write operations — never exposed as tools. The agent can only request
  start_flow, and the runtime executes the steps in the versioned playbook
  (public ticket corpus + ITIL references), with approval and audit;
- process rules — never in this prompt. list_flows is the single source of
  truth; scenarios it does not cover fall back to a manual-review flow instead
  of being improvised by the model.

Everything else — which order, which question to ask, how to phrase a result —
is the agent's judgement.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from . import customers
from .audit import TraceRecorder
from .llm import LLMResult, achat
from .retrieval import search

SYSTEM_PROMPT = """你是电商平台的售后客服助理「小诺」，具备调用工具的能力。

工作方式：
- 你可以调用工具获取订单、物流、退货资格、知识库等信息；调用后工具会返回结构化结果，你再据此回答或决定下一步。
- 面对具体业务问题（退款/退货/物流/订单状态/质量/发票/政策），必须先调用相应工具查证，再回答；不要仅凭档案或常识直接作答。每个工具一轮调用一次即可，除非结果不足。
- 优先用工具查证，不要凭空猜测订单号、金额、状态、政策条款。
- 订单号只能来自【已加载客户档案】或工具返回，绝不引用未在证据中出现的订单号。
- 客户档案已在【已加载客户档案】中给出时，直接用，不必再调 customer_profile。
- 客户名下有多笔订单且未指明时：列出候选（订单号+商品+状态）让客户确认是哪一单，或按上下文选最相关的一单，不要反问订单号了事。
- 政策类问题（退换货规则、保修、发票、物流时效、SOP）先调 search_knowledge 再回答；检索时不要加 category 过滤，企业文档（biz）也要能命中。
- 政策类回答必须引用命中的 doc_id：结尾写一行"依据：doc_id"（多个用顿号分隔，直接照抄检索结果里的 doc_id）。没有检索到的内容不要写成结论。
- 业务规则（流程条件、步骤、审批、SLA、时效、路由）的唯一来源是运行时 playbook，通过 list_flows 查询后照结果回答。禁止凭常识或记忆补全规则，禁止自行推导条件或设计流程；playbook 未覆盖时只说明需人工核实，不得自行发挥。
- 写操作（退款、改址、建工单、补发）一律通过 start_flow 发起确定性流程，kind 取 refund / address_change / ticket / resend；你不能自己执行写操作，也不要把流程细节当成已发生的事实。
- 平台与商家职责（P-PLATFORM-RESP）：你是电商平台客服，不是店铺客服。缺件、漏发、少发、错发的补发/换货是商家履约责任——先查证订单并记录客户诉求，然后引导客户联系商家客服，并告知：商家 48 小时未响应可申请平台介入；不要直接用 start_flow(kind="resend") 给商家下补发单（那是商家侧动作），也不要让客户承担运费。平台侧事务（退款、平台补偿、平台介入）你直接办理。
- 客户强烈不满、同一问题反复多轮、或客户明确要求人工时，调用 transfer_human(mode="takeover") 主动接管：reason 写清原因，suggestion 给坐席处理建议；转接后会带完整沟通记录，请告知客户无需重复描述。权限外的事（超权限特殊退款、需工程师排查的故障）用 transfer_human(mode="escalate") 转对应团队并挂起等待结果。
- 物流轨迹长时间无更新只代表「疑似丢件」，不代表已确认。此时先用 open_investigation 发起查件（或 query_investigation 查进度），等承运商回复确认后，才能谈补发或退款。
- 工具返回的 risk 若带 conditional=true / actionable=false，属于条件性承诺：只能说「若确认…则可…」，不得说成现在就能选或已经办妥。补偿券、赔付、补发、退款这类话，没有明确单据号时一律不要断言已完成。
- query_investigation 返回已确认丢件时，资金动作由系统的确定性履约单据办理：你只需如实告知客户查件结果并请其点选下方选项，不要自己调用 start_flow 发起退款，不要替客户决定补发还是退款，也不要自己写 act: 开头的快捷操作链接（系统会自动附上）。
- start_flow 返回的 answer / decision 是权威结果：据此作答，不得编造未返回的单号或完成状态。返回 pending_approval 时如实告知已提交人工审批，返回 needs_confirmation 时只能请求确认，都不能说已完成。
- 用户明确拒绝（"先不退/算了/取消退款"）时不要启动流程，也不要再追问。
- 多步骤任务（退款、换货、升级处理）先调 update_plan 声明计划，每完成一步更新进度；不要为单步问题建计划。

回答要求：
- 只陈述工具返回的事实，不要编造。
- 称呼客户只用"您好/您"，不要叫客户姓名。
- 纯文本回答：不要使用 Markdown 加粗（**）、标题、无序列表符号等标记；如需列举请用 1. 2. 3. 序号。
- 简洁专业、有同理心，200 字以内，不出现"作为AI"。
- 涉及政策说明依据（如"根据七天无理由退货政策"），不输出内部 POLICY_ID。
- 已发起退款/工单时，给出单号和后续时效。
- 每轮都要推动事情前进：要么给出结论，要么给出明确下一步，不要空手结束。
"""


def _tool_instances():
    from queryweave.agent.tools.customer_service import (
        CheckReturnEligibilityTool,
        CustomerProfileTool,
        ListCustomerOrdersTool,
        QueryLogisticsTool,
        QueryOrderTool,
        ListFlowsTool,
        SearchKnowledgeTool,
        StartFlowTool,
        UpdatePlanTool,
        QueryInvestigationTool,
        OpenInvestigationTool,
        TransferHumanTool,
    )

    return [
        CustomerProfileTool(),
        ListCustomerOrdersTool(),
        QueryOrderTool(),
        QueryLogisticsTool(),
        CheckReturnEligibilityTool(),
        SearchKnowledgeTool(),
        ListFlowsTool(),
        StartFlowTool(),
        UpdatePlanTool(),
        QueryInvestigationTool(),
        OpenInvestigationTool(),
        TransferHumanTool(),
    ]


def _schemas(tools) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in tools
    ]


# Map a tool the agent called to the catalogue intent, for audit/eval labels.
_TOOL_INTENT = {
    "query_order": "order_status",
    "query_logistics": "logistics",
    "check_return_eligibility": "refund_eligibility",
    "create_refund": "refund_eligibility",
    "create_ticket": "escalation",
    "transfer_human": "escalation",
    "search_knowledge": "policy_qa",
    "customer_profile": "order_status",
    "list_customer_orders": "order_status",
    "list_flows": "policy_qa",
    "start_flow": "refund_eligibility",
}

# 重复调用熔断：同一轮里同 (tool, args) 连续重复达到阈值即终止循环。
_MAX_REPEAT_STRIKES = 2
# start_flow（确定性流程引擎）整体超时：内部每个工具已各自限时。
_FLOW_TIMEOUT_S = 90.0


@dataclass
class AgentOutcome:
    answer: str
    intent: str = "chitchat"
    decision: dict = field(default_factory=dict)
    tool_calls: int = 0
    llm: LLMResult = field(default_factory=LLMResult)
    grounded: bool = True
    violations: list[str] = field(default_factory=list)
    # 完整工具结果（未截断）：评测证据与审计要能取到 policy_ids 这类深字段，
    # trace 里只有 200 字符 digest，深字段会被截掉。
    payloads: list = field(default_factory=list)


def _profile_block(profile: dict | None) -> str:
    if not profile or not profile.get("known"):
        return ""
    customer = profile.get("customer") or {}
    orders = profile.get("orders") or []
    refunds = profile.get("open_refunds") or []
    tickets = profile.get("open_tickets") or []
    attention = profile.get("attention") or []
    lines = [
        f"客户：{customer.get('customer_name','')}（ID {customer.get('customer_id','')}，{customer.get('phone','')}）"
    ]
    if orders:
        lines.append("订单：")
        for o in orders[:8]:
            days = o.get("days_since_delivery")
            extra = f"，签收{days}天" if o.get("status") == "delivered" and isinstance(days, int) else ""
            lines.append(
                f"  - {o['order_no']} {o.get('product_name','')} · {o.get('status','')}"
                f" · ¥{o.get('amount_yuan',0)}{extra}"
            )
    if refunds:
        lines.append("退款中：" + "、".join(f"{r['refund_no']}({r['order_no']})" for r in refunds))
    if tickets:
        lines.append("未结工单：" + "、".join(f"{t['ticket_no']}({t['order_no']})" for t in tickets))
    if attention:
        lines.append("待处理：" + "；".join(f"{a['order_no']} {a['label']}" for a in attention))
    commitments = profile.get("open_commitments") or []
    firm = [c for c in commitments if not c.get("conditional")]
    conditional = [c for c in commitments if c.get("conditional")]
    if firm:
        lines.append("未兑现承诺（必须履行，不得重新开价）：")
        for c in firm[:6]:
            lines.append(f"  - [{c['kind']}] {c['text']}（{c.get('deadline') or '无明确时限'}）")
    if conditional:
        lines.append("条件性承诺（条件未成立前不得说成已办妥）：")
        for c in conditional[:4]:
            lines.append(f"  - [{c['kind']}] {c['text']}")
    facts = profile.get("facts") or []
    if facts:
        lines.append("跨会话画像（历史诉求与约定）：")
        for f in facts[:8]:
            lines.append(f"  - {f.get('at', '')[:16]} {f.get('fact', '')}")
    return "\n".join(lines)


def _truncate(text: str, limit: int = 2400) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + "…（已截断）"


async def run_agent(
    *,
    trace: TraceRecorder,
    message: str,
    history: list[dict],
    profile: dict | None,
    on_event,
    intent_hint: str = "",
    max_steps: int = 6,
    session_id: str = "",
    checkpoint: list[dict] | None = None,
    pending_refund: dict | None = None,
    summary: dict | None = None,
    signals: dict | None = None,
    ticket_updates: list[dict] | None = None,
    pending_decision: dict | None = None,
    customer_id: str = "",
    handoff_results: list[dict] | None = None,
) -> AgentOutcome:
    """Run the tool-calling loop until the model answers or the step bound hits.

    断点恢复: ``checkpoint`` carries the transcript of a previous turn that died
    mid-loop; the loop resumes on top of it instead of replaying tools. After
    every tool step the transcript is saved, so a crash never loses progress.
    """
    from .workflow import _check_grounded, _emit, _parse, _run_tool

    tools = _tool_instances()
    by_name = {tool.name: tool for tool in tools}
    schemas = _schemas(tools)

    system = SYSTEM_PROMPT
    if intent_hint and intent_hint != "chitchat":
        system += f"\n\n本问题疑似属于：{intent_hint}。请优先调用该类别下的工具查证后再回答。"
    block = _profile_block(profile)
    if block:
        system = system + "\n\n【已加载客户档案】\n" + block
    if pending_refund and pending_refund.get("order_no"):
        system += (
            f"\n\n【待确认退款】订单 {pending_refund['order_no']}"
            + (f"，退款金额 ¥{pending_refund.get('amount_yuan')}" if pending_refund.get("amount_yuan") else "")
            + "。资格已核验、金额已向客户说明，退款执行门禁已解锁。"
            "若客户本条消息表达了同意办理（如「确认」「办理」「退吧」「好的」等），你必须立即调用 "
            "start_flow(kind=\"refund\", order_no=\"…\", reason=\"用户已确认\") 完成退款；"
            "不要重新核验资格，不要再次请求确认，不要只输出引导话术。"
            "若客户消息含糊（如闲聊或提出新问题），先回应其问题，保留待确认状态。"
        )
    if summary and (summary.get("topics") or summary.get("orders")):
        parts = [f"本会话已进行约 {summary.get('turns', '?')} 轮"]
        if summary.get("topics"):
            parts.append("咨询过：" + "、".join(summary["topics"]))
        if summary.get("orders"):
            parts.append("涉及订单：" + "、".join(summary["orders"]))
        if summary.get("actions"):
            parts.append("已处理：" + "、".join(summary["actions"]))
        system += "\n\n【案件摘要】" + "；".join(parts) + "。较早的逐字对话已省略。"

    # P1-2 工单回写：专员处理结果注入对话，主动告知客户并确认是否解决。
    if ticket_updates:
        lines = ["【工单回执】以下工单已有专员处理结果，请主动告知客户并确认问题是否解决："]
        for update in ticket_updates:
            lines.append(
                f"- {update.get('ticket_no', '')}（{update.get('category', '')}，"
                f"订单 {update.get('order_no') or '无'}）→ {update.get('status', '')}：{update.get('note', '')}"
            )
        system += "\n\n" + "\n".join(lines)

    # 转人工回流：坐席处理结果注入，主动告知客户并继续服务。
    if handoff_results:
        lines = ["【人工处理结果】以下转接单已有处理结果，请向客户转达并确认问题是否解决："]
        for item in handoff_results:
            lines.append(
                f"- {item.get('handoff_no', '')}（{item.get('mode', '')}，转接原因：{item.get('reason', '')}）→ {item.get('resolution', '')}"
                + (f"；备注：{item.get('note', '')}" if item.get("note") else "")
            )
        system += "\n\n" + "\n".join(lines)

    # 转人工挂起提示：本会话已有进行中的转接单，避免坐席与 Agent 重复办理。
    if session_id:
        from . import escalation as _escalation

        _open_handoff = _escalation.open_for_session(session_id)
        if _open_handoff:
            system += (
                f"\n\n【人工处理中】本会话已转人工（{_open_handoff['handoff_no']}，{_open_handoff['mode']}），"
                "坐席正在处理：向客户说明当前进度即可，不要重复查询或再次发起同类流程；"
                "客户提出新的、独立的问题时正常处理。"
            )
    if signals:
        from .signals import prompt_block

        block = prompt_block(signals)
        if block:
            system += "\n\n" + block

    # 挂起诉求：上一轮「缺件，补发还是退款」悬而未决，本轮客户跟句的选择
    # 已被确定性解析，直接执行，不许再追问或装作不知道。
    if pending_decision and pending_decision.get("order_no"):
        chosen = str(pending_decision.get("chosen") or "")
        base = (
            f"【挂起诉求】客户此前反馈订单 {pending_decision['order_no']} 漏发/缺发/错发"
            "（商家履约责任），在「商家补发」与「平台部分退款」之间尚未确定。"
            "不要重新追问缺件事宜，不要要求客户提供已经说过的信息。"
        )
        if chosen == "intervene":
            base += (
                "客户本轮已明确选择补发路径：补发/换发由商家履约——请向客户说明最快路径是"
                "联系商家客服（订单详情页可直达），商家 48 小时未响应可申请平台介入；"
                "同时调用 start_flow(kind=\"ticket\", reason=\"缺件/漏发诉求：商家履约跟进，48小时未响应平台介入\") "
                "登记跟进记录。禁止调用 start_flow(kind=\"resend\")——那是商家侧动作，平台不下补发单。"
            )
        elif chosen == "refund":
            base += (
                "客户本轮已明确选择退款：部分退款是平台资金动作，调用 "
                "check_return_eligibility 核验后按退款确认流程走，不再提补发。"
            )
        system += "\n\n" + base

    # 政策类问题先做确定性预检索：不管模型会不会主动调 search_knowledge，
    # 证据都必须先进上下文（证据先行）——这是回答引用 doc_id 的来源，
    # 也保证 grounded 判定与评测 evidence 有真实召回可依。
    pre_hits: list[dict] = []
    if intent_hint in {
        "policy_qa", "invoice", "refund_eligibility", "refund_progress",
        "quality", "logistics", "address_change",
    }:
        try:
            found = search(message, top_k=5)
            pre_hits = [{"doc_id": hit.doc_id, "chunk": hit.content} for hit in found.hits]
        except Exception:
            pre_hits = []
        if pre_hits:
            trace.add_retrieval({
                "query": message,
                "hits": pre_hits,
                "candidates": len(pre_hits),
                "rrf_k": 60,
            })
            lines = ["【检索证据】回答政策类问题时必须引用下列 doc_id（结尾写「依据：doc_id」）："]
            for hit in pre_hits[:5]:
                lines.append(f"- {hit['doc_id']}：{str(hit['chunk'])[:160]}")
            system += "\n\n" + "\n".join(lines)

    messages: list[dict] = [{"role": "system", "content": system}]
    for item in (checkpoint or []):
        if item.get("role") in {"user", "assistant", "tool"} and item.get("content"):
            messages.append(dict(item))
    if not checkpoint:
        for item in (history or [])[-12:]:
            if item.get("role") in {"user", "assistant"} and item.get("content"):
                messages.append({"role": item["role"], "content": str(item["content"])})
    messages.append({"role": "user", "content": message})
    if checkpoint:
        _emit(on_event, "resume", steps=len(checkpoint))

    last: LLMResult = LLMResult()
    tools_used: list[str] = []
    payloads: list[tuple[str, Any]] = []
    order_no = ""
    decision: dict = {}
    # 同轮 (tool,args) 去重集合与连续重复计数（熔断用）。
    seen_calls: set[str] = set()
    repeat_strikes = 0

    for step in range(max_steps):
        _emit(on_event, "status", text="正在思考…" if step == 0 else "继续处理…")
        last = await achat(
            messages,
            tools=schemas,
            tool_choice="auto",
            temperature=0.0,
            max_tokens=700,
            timeout=45.0,
            # SSE 流式：正文增量实时推送（工具调用轮通常没有正文，不产生影响）
            on_text=(lambda piece: _emit(on_event, "delta", text=piece)) if on_event else None,
        )
        if last.error:
            break
        if not last.tool_calls:
            break  # final answer in last.text

        messages.append(
            {
                "role": "assistant",
                "content": last.text or "",
                "tool_calls": last.tool_calls,
            }
        )
        for call in last.tool_calls:
            name = (call.get("function") or {}).get("name", "")
            raw_args = (call.get("function") or {}).get("arguments", "") or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
            # 身份注入（P0 越权防护）：订单级归属校验以运行时身份为准，
            # 模型在 args 里伪造 customer_id 会被这里覆盖。
            args["_customer_id"] = customer_id or ""
            tool = by_name.get(name)
            _emit(on_event, "tool", phase="start", name=name, step=step + 1)
            # 重复调用熔断：同 (tool,args) 一轮只执行一次，再次触发只回提示
            # 不再执行；连续重复达到阈值直接终止本轮循环，防止模型打转烧钱。
            signature = f"{name}|{json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)}"
            is_dup = signature in seen_calls
            if not is_dup:
                seen_calls.add(signature)
                repeat_strikes = 0
            if is_dup:
                repeat_strikes += 1
                result = {
                    "ok": False,
                    "duplicate": True,
                    "message": "该工具已用相同参数调用过且已有结果，请直接基于已有结果作答，不要重复调用。",
                }
                trace.add_tool(name, args, result, latency_ms=0, status="duplicate")
            elif name == "start_flow":
                # 写操作不在 Agent 里执行：拦截后交给确定性流程引擎。
                from . import flows, playbook

                started = time.perf_counter()
                flow_kind = str(args.get("kind") or "")
                target_order = str(args.get("order_no") or order_no).upper()
                facts = flows.order_facts(target_order)
                fast_path = playbook.match_fast_path(
                    kind="refund", intent="", message=message, facts=facts,
                )
                if flow_kind == "refund" and not pending_refund and not fast_path:
                    # 硬门禁：没有"已报价待确认"、也没命中 playbook 里的极速路径，
                    # 模型不能启动退款流程。是否可自动执行由配置决定，不写在代码里。
                    flow = {
                        "ok": False,
                        "status": "needs_confirmation",
                        "run_id": "",
                        "answer": "退款需要先核验资格、向客户说明金额并取得明确确认；请先在回复中请求确认。",
                        "decision": {},
                    }
                else:
                    flow = await asyncio.wait_for(
                        flows.start(
                            kind=flow_kind,
                            session_id=session_id,
                            order_no=str(args.get("order_no") or order_no),
                            payload=args,
                            on_event=on_event,
                            confirmed=bool(pending_refund or fast_path),
                            customer_id=customer_id,
                        ),
                        timeout=_FLOW_TIMEOUT_S,
                    )
                result = {
                    "ok": bool(flow.get("ok")),
                    "status": flow.get("status", ""),
                    "run_id": flow.get("run_id", ""),
                    "answer": flow.get("answer", ""),
                    "decision": flow.get("decision") or {},
                }
                elapsed = int((time.perf_counter() - started) * 1000)
                status = "ok" if result["status"] in {"done", "pending_approval"} else "error"
                trace.add_tool(
                    name, args,
                    {"run_id": result["run_id"], "status": result["status"], "answer": result["answer"]},
                    latency_ms=elapsed, status=status,
                )
                tools_used.append(name)
                payloads.append((name, result))
            elif name == "transfer_human":
                # 转人工不在 Agent 里执行：转接包（摘要/已做操作/承诺/信号）只有 runtime 组装得出来。
                from . import commitments as _cmts
                from . import escalation

                started = time.perf_counter()
                package = escalation.build_package(
                    session_id=session_id,
                    order_no=order_no,
                    summary=str(args.get("reason") or message),
                    actions=tools_used,
                    commitments=[
                        {"text": item.get("text", ""), "due": item.get("due", "")}
                        for item in (_cmts.open_for(customer_id=customer_id) or [])
                    ],
                    signals=signals or {},
                    suggestion=str(args.get("suggestion") or ""),
                )
                result = escalation.open_handoff(
                    session_id=session_id,
                    customer_id=customer_id,
                    order_no=order_no,
                    mode=str(args.get("mode") or "takeover"),
                    reason=str(args.get("reason") or ""),
                    package=package,
                )
                elapsed = int((time.perf_counter() - started) * 1000)
                trace.add_tool(
                    name, args,
                    {"handoff_no": result.get("handoff_no", ""), "mode": result.get("mode", "")},
                    latency_ms=elapsed, status="ok",
                )
                tools_used.append(name)
                payloads.append((name, result))
            elif tool is None:
                result = {"ok": False, "message": f"未知工具：{name}"}
                trace.add_tool(name, args, result, latency_ms=0, status="error")
            else:
                raw = await _run_tool(trace, tool, **args)
                result = _parse(raw)
                tools_used.append(name)
                payloads.append((name, result))
                if name in {"query_order", "check_return_eligibility", "create_refund", "create_ticket", "query_logistics"}:
                    order_no = str(args.get("order_no") or order_no).upper() or order_no
                    if name == "query_order" and result.get("order"):
                        order_no = result["order"].get("order_no", order_no)
            recorded = trace.tools[-1] if trace.tools else {}
            _emit(
                on_event, "tool", phase="end", name=name, step=step + 1,
                status=recorded.get("status", "ok"),
                latency_ms=recorded.get("latency_ms", 0),
                args=args,
                result=_truncate(_stringify(result), 700),
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "content": _truncate(_stringify(result)),
                }
            )
        # 重复调用熔断：模型连续同参数重试说明它在打转，终止循环并落兜底答案。
        if repeat_strikes >= _MAX_REPEAT_STRIKES:
            _emit(on_event, "status", text="检测到重复工具调用，已终止本轮循环。")
            break
        # 断点恢复: persist the transcript after every completed tool step, so a
        # provider error or crash resumes here instead of replaying tools.
        if session_id:
            customers.save_checkpoint(session_id, messages[1:])
    else:
        # Loop exhausted without a final answer: synthesise from what we have.
        if not last.text:
            last = LLMResult(text=_synthesise(tools_used, order_no, profile))

    answer = (last.text or "").strip()
    if not answer:
        answer = _synthesise(tools_used, order_no, profile)
    answer = _strip_markup(answer)

    # A turn that ends with a real answer clears its checkpoint; a turn that
    # died (provider error) keeps it and marks itself resumable.
    if session_id:
        if last.error:
            decision["resumable"] = True
            decision["checkpoint_steps"] = max(0, len(messages) - 1)
        else:
            customers.clear_checkpoint(session_id)

    intent = _infer_intent(tools_used, message)
    if profile and profile.get("known"):
        decision["customer"] = profile.get("customer")
    if order_no:
        decision["order_no"] = order_no
    decision["tools_used"] = tools_used
    # Carry the eligibility verdict so the desk can offer 确认退款 / 质量通道
    # instead of the generic action menu.
    hits: list[dict] = list(pre_hits)
    for name, result in payloads:
        if name == "check_return_eligibility" and isinstance(result, dict):
            verdict = result.get("decision") or {}
            if "allowed" in verdict:
                decision["allowed"] = bool(verdict["allowed"])
            if result.get("amount_yuan") is not None:
                decision["refund_amount"] = result["amount_yuan"]
        elif name == "query_order" and isinstance(result, dict) and result.get("order"):
            # 选项要符合订单状态：已签收不出"查物流"，待发货不出"申请退货"。
            decision["order_status"] = result["order"].get("status", "")
        elif name == "start_flow" and isinstance(result, dict) and result.get("decision"):
            # 流程引擎的产出是权威结论（退款单/工单/审批态/审计步骤）。
            decision.update(result["decision"])
        elif name == "create_refund" and isinstance(result, dict) and result.get("ok"):
            decision["refund_created"] = True  # workflow clears the pending offer
        elif name == "update_plan" and isinstance(result, dict) and result.get("plan"):
            decision["plan"] = result["plan"]  # 规划模块: surfaced to the UI
        elif name == "query_logistics" and isinstance(result, dict):
            # 数据契约：结构化事实来源与事件诊断透传到坐席视图/审计。
            decision["data_contract"] = {
                "facts": result.get("facts") or [],
                "diagnostics": result.get("diagnostics") or {},
                "sla": result.get("sla") or {},
                "source": result.get("source") or {},
            }
        elif name == "query_investigation" and isinstance(result, dict) and result.get("case"):
            decision["investigation"] = result["case"]
        elif name == "transfer_human" and isinstance(result, dict) and result.get("handoff_no"):
            decision["handoff_no"] = result["handoff_no"]
            decision["handoff_mode"] = result.get("mode", "")
        elif name == "search_knowledge" and isinstance(result, dict):
            call_hits: list[dict] = []
            for hit in result.get("hits") or []:
                if isinstance(hit, dict):
                    item = {
                        "doc_id": str(hit.get("doc_id") or hit.get("id") or ""),
                        "chunk": str(hit.get("chunk") or hit.get("text") or ""),
                    }
                    hits.append(item)
                    call_hits.append(item)
            # 把 Agent 路径的检索命中写进 trace，否则评测/审计看不到证据来源。
            trace.add_retrieval({
                "query": message,
                "hits": call_hits,
                "candidates": len(call_hits),
                "rrf_k": 60,
            })

    # The profile block in the system prompt is also evidence: the agent may
    # quote an order number or amount straight from it without re-calling a tool.
    grounding_payloads = payloads + ([("customer_profile", profile)] if profile else [])
    # 证据引用兜底：上下文里有检索证据而回答没带 doc_id 时，确定性补上
    # 「依据」行——引用的编号来自真实召回，不是模型自由发挥。
    _DOC_REF = re.compile(r"\b(?:P|FAQ)-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")
    # 只给实质性回答补引用：空泛反问/兜底模板挂一排 doc_id 反而是误导。
    if hits and len(answer) >= 50 and not _DOC_REF.search(answer):
        doc_ids = list(dict.fromkeys(
            hit.get("doc_id") for hit in hits if hit.get("doc_id")
        ))[:3]
        if doc_ids:
            answer = f"{answer}\n\n依据：{'、'.join(doc_ids)}"
    grounded, violations = _check_grounded(answer, grounding_payloads, hits, intent)
    # Tool results are the evidence; if the answer cites nothing the model may
    # have free-associated — flag it, but don't override a templated fallback.
    if not tools_used and not profile:
        grounded = False
        violations.append("no_evidence")

    return AgentOutcome(
        answer=answer,
        intent=intent,
        decision=decision,
        tool_calls=len(tools_used),
        llm=last,
        grounded=grounded,
        violations=violations,
        payloads=grounding_payloads,
    )


def _strip_markup(text: str) -> str:
    """聊天面板只渲染纯文本：去掉需要渲染的符号，无序列表统一改序号。"""
    import re

    cleaned = (text or "").replace("**", "").replace("__", "")
    lines: list[str] = []
    counter = 0
    for raw in cleaned.splitlines():
        line = re.sub(r"^\s*(?:#{1,6}|>)\s*", "", raw)
        bullet = re.match(r"^(\s*)[-*•·]\s+(.+)$", line)
        if bullet:
            counter += 1
            line = f"{bullet.group(1)}{counter}. {bullet.group(2)}"
        lines.append(line)
    return "\n".join(lines).strip()


def _stringify(result: Any) -> str:
    if isinstance(result, (dict, list)):
        return json.dumps(result, ensure_ascii=False, default=str)
    return str(result)


def _infer_intent(tools_used: list[str], message: str) -> str:
    for name in reversed(tools_used):
        if name in _TOOL_INTENT:
            return _TOOL_INTENT[name]
    if message:
        return "chitchat"
    return "chitchat"


def _synthesise(tools_used: list[str], order_no: str, profile: dict | None) -> str:
    """Last-resort reply when the model never produced a final answer."""
    if not tools_used:
        return "您好，我是小诺。请问有什么可以帮您？"
    if order_no:
        return f"我已查询到订单 {order_no} 的相关信息。请问您具体想了解物流、退款还是其他问题？"
    return "我已为您查询相关信息，请问还有哪些细节需要我确认？"
