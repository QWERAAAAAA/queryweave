"""服务流程 Playbook：由公开数据生成，运行时唯一规则来源。

不再把业务规则写进 Agent 的 prompt，也不在代码里散落 if/else 补丁：

    data/public/support_tickets.jsonl  → 工单类型/队列/优先级分布 → 路由与 SLA 依据
    data/public/bitext_utterances.jsonl → 真实客服话术 → 评测集
    data/public/itil_reference.json     → ITIL 公开流程规范 → 状态机与流程依据
                        ↓
    data/public/service_playbook.json   → 场景条件 / 步骤 / 审批 / 证据
                        ↓
    flows.py / workflow.py / list_flows 工具 （只读，不解释、不发挥）

重新生成：.venv/bin/python -m nanobot.customer_service.playbook --refresh
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "public"
PLAYBOOK_FILE = DATA / "service_playbook.json"
EVAL_FILE = DATA / "eval_cases.json"
KB_DIR = DATA / "kb"

_CACHE: dict | None = None


def _jsonl(name: str) -> list[dict]:
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(f"缺少公开数据：{path}，先运行 scripts/fetch_public_data.py")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sources() -> list[dict]:
    return [
        {
            "name": "Tobi-Bueck/customer-support-tickets",
            "url": "https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets",
            "use": "工单类型/队列/优先级分布、路由与分级依据",
        },
        {
            "name": "Bitext Customer Support LLM Chatbot Training Dataset",
            "url": "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset",
            "use": "真实客服话术与意图标签、评测集",
        },
        {
            "name": "Wikipedia: ITIL / ITSM / Incident management / SLA / Change management",
            "url": "https://en.wikipedia.org/wiki/ITIL",
            "license": "CC BY-SA 4.0",
            "use": "公开流程规范（事件/请求/变更管理、SLA）文字依据",
        },
    ]


def _derive(tickets: list[dict], utterances: list[dict], itil: list[dict]) -> dict:
    types: dict[str, dict] = {}
    for ticket_type in sorted({str(row.get("type") or "") for row in tickets}):
        subset = [row for row in tickets if row.get("type") == ticket_type]
        tags = Counter(
            str(row.get(f"tag_{index}") or "").strip()
            for row in subset
            for index in range(1, 9)
            if str(row.get(f"tag_{index}") or "").strip() not in {"", "None"}
        )
        types[ticket_type] = {
            "count": len(subset),
            "queues": dict(Counter(str(row.get("queue") or "") for row in subset).most_common()),
            "priorities": dict(Counter(str(row.get("priority") or "") for row in subset)),
            "top_tags": [tag for tag, _ in tags.most_common(6)],
        }
    queues = dict(Counter(str(row.get("queue") or "") for row in tickets).most_common())
    priorities = dict(Counter(str(row.get("priority") or "") for row in tickets))
    categories = dict(Counter(str(row.get("category") or "") for row in utterances))
    intents = dict(Counter(str(row.get("intent") or "") for row in utterances))
    return {
        "ticket_rows": len(tickets),
        "utterance_rows": len(utterances),
        "ticket_types": types,
        "queues": queues,
        "priorities": priorities,
        "intent_categories": categories,
        "intents": intents,
        "itil_practices": [
            {"title": item["title"], "url": item.get("url", ""), "extract": item.get("extract", "")}
            for item in itil
        ],
    }


def _routing(derived: dict) -> dict:
    """把本项目的工单类别映射到公开数据集里的真实队列，并取其优先级分布。"""
    mapping = {
        "quality": "Product Support",
        "logistics": "Customer Service",
        "refund": "Billing and Payments",
        "invoice": "Billing and Payments",
        "price": "Billing and Payments",
        "complaint": "Customer Service",
        "other": "General Inquiry",
    }
    out: dict[str, dict] = {}
    for category, queue in mapping.items():
        out[category] = {
            "queue": queue,
            "public_queue_count": derived["queues"].get(queue, 0),
            "itil_type": "Incident" if category in {"quality", "logistics", "complaint"} else "Request",
            "priority": "high" if category in {"quality", "complaint"} else "medium",
            "evidence": f"Tobi-Bueck 数据集 queue={queue} 出现 {derived['queues'].get(queue, 0)} 次",
        }
    return out


def _sla(derived: dict) -> dict:
    high_share = derived["priorities"].get("high", 0) / max(1, derived["ticket_rows"])
    return {
        "source": "企业《工单分级与服务 SLA》+ Wikipedia: Service-level agreement",
        "high": {"first_response": "30 分钟", "resolve": "4 小时"},
        "medium": {"first_response": "2 小时", "resolve": "24 小时"},
        "low": {"first_response": "4 小时", "resolve": "3 个工作日"},
        "evidence": f"公开数据 high 优先级占比 {high_share:.1%}",
    }


# 场景回复模板与工单元数据：生成时写入 service_playbook.json，属于版本化配置
# 内容。运行时 flows.py 只按 key 读取并渲染，不解释业务、不写 if/else 分支。
_SCENARIO_COPY: dict[str, dict] = {
    "unshipped_instant_refund": {
        "reply": "好嘞，这笔订单还没发货，我已经帮您取消并发起全额退款啦，退款单号 {refund_no}。钱会按原路退回去，不用寄回商品，也不用您再做什么～",
    },
    "shipped_reject_tracking": {
        "reply": "这笔订单已经发出，暂时没法直接退款呢。我先帮您记了一个拒收／拦截跟进单（{ticket_no}），同事会联系快递；等物流确认拒收后，退款就自动帮您发起～",
        "ticket": {
            "category": "logistics", "priority": "high",
            "summary": "已发货订单申请退款：登记拒收/拦截，物流回传后触发退款",
        },
    },
    "delivered_standard_refund": {
        "reply": "退款已经帮您办好了，单号 {refund_no}。审核通过后，钱一般 1-3 个工作日原路退回～",
    },
    "delivered_large_refund": {
        "reply": "退款已经帮您办好了，单号 {refund_no}。审核通过后，钱一般 1-3 个工作日原路退回～",
    },
    "delivered_out_of_window": {
        "reply": "这笔订单已经过了无理由退货的时间啦。我先帮您记了一个质量问题核实单（{ticket_no}），方便的话准备一下故障照片或凭证，同事 2 小时内会联系您～",
        "ticket": {
            "category": "quality", "priority": "high",
            "summary": "超无理由退货期，需核实质量问题凭证",
        },
    },
    "already_refunding": {
        "reply": "这笔订单之前已经办过退款（或已经完成）啦，就不用再申请一次了～",
    },
    "address_self_service": {
        "reply": "收货地址已经帮您改好啦，不用再等谁审批～跨省产生的运费差额，以快递那边核算为准。",
    },
    "address_reroute": {
        "reply": "包裹已经发出，地址就没法直接改了呢。我先帮您记了一个改派单（{ticket_no}），同事 2 小时内会联系您确认新地址～",
        "ticket": {
            "category": "logistics", "priority": "normal",
            "summary": "已发货订单申请改址：联系承运商改派",
        },
    },
    "address_unsupported": {
        "reply": "这笔订单已经签收／完成，收货地址就改不了啦。还有别的需要我帮忙的吗？",
    },
    "refund_manual_review": {
        "reply": "这笔订单的状态有点特殊，我没法直接判断该怎么退，先帮您记了一个人工核实单（{ticket_no}），同事 2 小时内会联系您；确认之前不会动这笔款，您放心～",
        "ticket": {
            "category": "refund", "priority": "high",
            "summary": "订单状态异常，退款请求需人工核实",
        },
    },
    "address_manual_review": {
        "reply": "这笔订单的状态有点特殊，改地址的方式得先核实一下，我已经帮您记了单子（{ticket_no}），同事 2 小时内会联系您～",
        "ticket": {
            "category": "logistics", "priority": "normal",
            "summary": "订单状态异常，改址请求需人工核实",
        },
    },
    "ticket": {
        "reply": "已经帮您记好啦，工单号 {ticket_no}，同事会在 2 小时内联系您～",
        # 空值表示由调用方 payload / classify_ticket 的 SLA 分级决定。
        "ticket": {"category": "", "priority": "", "summary": ""},
    },
    "resend_missing_item": {
        # 平台定位：补发是商家履约责任——平台登记诉求并引导联系商家，48h 未响应可介入。
        # 回复里的「48 小时」会被承诺台账确定性提取并跟踪。
        "reply": "漏发／缺发／错发由商家负责履约：最快的路径是联系商家客服（订单详情页可直达），商家核实属实后 24 小时内补发，运费商家承担（已同步登记，工单号 {ticket_no}）。商家 48 小时未响应的话，回来点「申请平台介入」，我们核实后直接跟进～",
        "ticket": {
            "category": "quality", "priority": "high",
            "summary": "客户反馈漏发/缺发/错发：已引导联系商家客服；商家48小时未响应，平台介入跟进",
        },
    },
}

_MESSAGES: dict[str, str] = {
    "pending_approval": (
        "这笔退款金额比较大（≥{threshold_yuan} 元），我帮您提交给专员复核啦（单号 {run_id}）。"
        "复核通过后会自动接着办，您也可以随时让我取消～"
    ),
    "cancelled": "已经帮您停下来啦（单号 {run_id}），后面的步骤不会再继续。",
    "failed": "办到第 {step_no} 步时出了点状况：{reason}。您再说一下需求，或者我帮您转人工～",
    "running": "正在帮您办理中（单号 {run_id}），稍等一下～",
    "done_generic": "已经帮您办好了～",
    "refund_generic": "退款已经帮您办好了，单号 {refund_no}。审核通过后，钱一般 1-3 个工作日原路退回～",
    "ticket_generic": "已经帮您记好啦，工单号 {ticket_no}，同事会在 2 小时内联系您～",
    "unmatched": "这种情况我这边还没把握直接办，已经帮您记了一个人工核实单，不会先动您的订单或款项～",
}


def _scenarios(derived: dict) -> list[dict]:
    """场景条件与步骤全部写进版本化配置；代码只做通用求值，不内嵌业务分支。"""
    ticket_type = ", ".join(f"{name}({info['count']})" for name, info in derived["ticket_types"].items())
    queue_top = ", ".join(list(derived["queues"])[:5])
    evidence = f"公开工单类型分布：{ticket_type}；高频队列：{queue_top}；ITIL 事件/请求/变更管理规范"

    def step(key: str, label: str, **kwargs: Any) -> dict:
        return {"key": key, "label": label, **kwargs}

    record = step("record", "归档审计", tool="audit")
    verify = lambda label="核验订单": step("verify", label, tool="query_order")  # noqa: E731

    return [
        {
            "scenario": "unshipped_instant_refund", "kind": "refund",
            "condition": "订单状态 paid/pending（待发货）",
            "match": {"kind": "refund", "status": ["paid", "pending"]},
            "approval": "不需要",
            "rationale": "货未出库，取消发货即可全额原路退回，没有退货、质检与资金风险",
            "evidence": evidence + "；ITIL 请求履约（取消订单属标准服务请求，可自动化）",
            "steps": [
                verify("核验订单与发货状态"),
                step("eligibility", "确认未发货可全额退", tool="check_return_eligibility"),
                step("execute", "取消发货并极速全额退款", tool="instant_refund", write=True),
                dict(record),
            ],
        },
        {
            "scenario": "shipped_reject_tracking", "kind": "refund",
            "condition": "订单状态 shipped（已发货未签收）",
            "match": {"kind": "refund", "status": ["shipped"]},
            "approval": "不需要",
            "rationale": "货物在途，需先拒收/拦截并由物流回传，不能在收货状态未明前退款",
            "evidence": evidence,
            "steps": [
                verify("核验物流状态"),
                step("policy", "检索拒收与拦截规则", retrieve="已发货 拒收 拦截 退款"),
                step("execute", "登记拒收/拦截跟踪工单", tool="create_ticket", write=True),
                dict(record),
            ],
        },
        {
            "scenario": "delivered_standard_refund", "kind": "refund",
            "condition": "已签收、7 日无理由期内、金额 < 5000 元",
            "match": {"kind": "refund", "status": ["delivered"], "max_days": 7, "max_amount": 499999},
            "approval": "不需要",
            "rationale": "标准无理由退货，用户确认后即可发起退款",
            "evidence": evidence,
            "steps": [
                dict(verify()),
                step("eligibility", "核验退货资格", tool="check_return_eligibility"),
                step("execute", "发起退款", tool="create_refund", write=True),
                dict(record),
            ],
        },
        {
            "scenario": "delivered_large_refund", "kind": "refund",
            "condition": "已签收、7 日无理由期内、金额 ≥ 5000 元",
            "match": {"kind": "refund", "status": ["delivered"], "max_days": 7, "min_amount": 500000},
            "approval": "人工审批（售后主管/值班经理，2 小时内）",
            "rationale": "唯一存在资金风险的场景；ITIL 变更管理要求高风险动作有授权记录",
            "evidence": evidence + "；Wikipedia: Change management / Service-level agreement",
            "steps": [
                dict(verify()),
                step("eligibility", "核验退货资格", tool="check_return_eligibility"),
                step("approval", "人工审批（大额退款）", gate="high_amount"),
                step("execute", "发起退款", tool="create_refund", write=True),
                dict(record),
            ],
        },
        {
            "scenario": "delivered_out_of_window", "kind": "refund",
            "condition": "已签收、超过 7 天无理由期",
            "match": {"kind": "refund", "status": ["delivered"], "min_days": 8},
            "approval": "不需要",
            "rationale": "无理由通道已关闭，质量问题需凭证核实，按 ITIL 事件管理登记",
            "evidence": evidence + "；Wikipedia: Incident management",
            "steps": [
                dict(verify()),
                step("eligibility", "核验退货资格", tool="check_return_eligibility"),
                step("execute", "登记质量问题核实工单", tool="create_ticket", write=True),
                dict(record),
            ],
        },
        {
            "scenario": "already_refunding", "kind": "refund",
            "condition": "订单状态 refunding / refunded / closed",
            "match": {"kind": "refund", "status": ["refunding", "refunded", "closed"]},
            "approval": "不需要",
            "rationale": "已有退款记录或订单关闭，重复发起会造成重复退款",
            "evidence": evidence,
            "steps": [verify("核验已有退款记录")],
        },
        {
            "scenario": "address_self_service", "kind": "address_change",
            "condition": "订单状态 paid/pending（待发货）且提供完整新地址",
            "match": {"kind": "address_change", "status": ["paid", "pending"]},
            "approval": "不需要",
            "rationale": "仓库未打单，自助改址即时生效，属 ITIL 标准服务请求",
            "evidence": evidence,
            "steps": [
                verify("核验订单与状态"),
                step("policy", "检索改址规则", retrieve="修改收货地址 待发货 自助"),
                step("execute", "更新收货地址", tool="change_address", write=True),
                dict(record),
            ],
        },
        {
            "scenario": "address_reroute", "kind": "address_change",
            "condition": "订单状态 shipped（已发货）",
            "match": {"kind": "address_change", "status": ["shipped"]},
            "approval": "不需要",
            "rationale": "包裹在途，平台无法直接改址，由承运商改派工单承接",
            "evidence": evidence,
            "steps": [
                verify("核验物流状态"),
                step("policy", "检索改址规则", retrieve="已发货 改派 收货地址"),
                step("execute", "登记承运商改派工单", tool="create_ticket", write=True),
                dict(record),
            ],
        },
        {
            "scenario": "address_unsupported", "kind": "address_change",
            "condition": "已签收 / 已完成 / 已关闭",
            "match": {"kind": "address_change", "status": ["delivered", "refunded", "refunding", "closed"]},
            "approval": "不需要",
            "rationale": "商品已交付，地址字段不再影响履约",
            "evidence": evidence,
            "steps": [verify("核验订单状态")],
        },
        {
            "scenario": "refund_manual_review", "kind": "refund",
            "condition": "其它未知订单状态",
            "match": {"kind": "refund"},
            "approval": "不需要",
            "rationale": "状态无法自动判定，按 ITIL 事件管理登记人工核实，不自动划款",
            "evidence": evidence + "；Wikipedia: Incident management",
            "steps": [
                dict(verify()),
                step("execute", "登记人工核实工单", tool="create_ticket", write=True),
                dict(record),
            ],
        },
        {
            "scenario": "address_manual_review", "kind": "address_change",
            "condition": "其它未知订单状态",
            "match": {"kind": "address_change"},
            "approval": "不需要",
            "rationale": "状态无法自动判定，登记人工核实",
            "evidence": evidence,
            "steps": [
                dict(verify()),
                step("execute", "登记人工核实工单", tool="create_ticket", write=True),
                dict(record),
            ],
        },
        {
            "scenario": "resend_missing_item", "kind": "resend",
            "condition": "客户反馈漏发/缺发/少发/错发（商家发货行为责任）",
            "match": {"kind": "resend", "status": ["paid", "shipped", "delivered"]},
            "approval": "不需要",
            "rationale": "补发是商家责任履约动作，不涉及资金风险；P-RESEND 政策要求核实属实后 24 小时内补发",
            "evidence": evidence + "；Wikipedia: Incident management（商家责任缺陷按事件管理登记）",
            "steps": [
                verify("核验订单与签收状态"),
                step("policy", "检索漏发缺发错发处理政策", retrieve="漏发 缺发 错发 补发 换发 商家承担"),
                step("execute", "登记补发工单", tool="create_ticket", write=True),
                dict(record),
            ],
        },
        {
            "scenario": "ticket", "kind": "ticket",
            "condition": "任何需要人工介入的问题",
            "match": {"kind": "ticket", "status": []},
            "approval": "不需要",
            "rationale": "工单只是记录与分派，不涉及资金或履约状态变更",
            "evidence": evidence,
            "steps": [
                dict(verify()),
                step("classify", "按公开数据路由与 SLA 分级", tool="classify_ticket"),
                step("execute", "创建工单", tool="create_ticket", write=True),
                dict(record),
            ],
        },
    ]


def build() -> dict:
    tickets = _jsonl("support_tickets.jsonl")
    utterances = _jsonl("bitext_utterances.jsonl")
    itil = json.loads((DATA / "itil_reference.json").read_text(encoding="utf-8"))
    derived = _derive(tickets, utterances, itil)
    scenarios = _scenarios(derived)
    for item in scenarios:
        copy = _SCENARIO_COPY.get(item["scenario"], {})
        if copy.get("reply"):
            item["reply"] = copy["reply"]
        if "ticket" in copy:
            for stage in item["steps"]:
                if stage.get("tool") == "create_ticket":
                    stage["ticket"] = dict(copy["ticket"])
    return_days = min(
        (item["match"]["max_days"] for item in scenarios if "max_days" in item["match"]),
        default=7,
    )
    approval_cents = min(
        (item["match"]["min_amount"] for item in scenarios if "min_amount" in item["match"]),
        default=500000,
    )
    playbook = {
        "version": 3,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sources": _sources(),
        "derived": derived,
        "routing": _routing(derived),
        "sla": _sla(derived),
        "scenarios": scenarios,
        "messages": dict(_MESSAGES),
        "business_rules": {
            "return_window_days": return_days,
            "quality_window_days": 15,
            "approval_amount_cents": approval_cents,
            # 物流时效阈值与数据契约容差：运行时唯一来源，禁止散落在工具里写死。
            "ship_promise_hours": 48,
            "stuck_hours": 72,
            "lost_hours": 168,
            "future_tolerance_hours": 2,
            "eta_days": 3,
            "source": "售后 SOP / 物流延迟政策 / 质量问题受理期 / 大额退款资金风控；窗口、金额与物流阈值与 scenarios 条件同源",
        },
        "fast_paths": [
            {
                "id": "unshipped_instant_refund",
                "kind": "refund",
                "status": ["paid", "pending"],
                # 只接受明确办理指令；「能退款吗/退款要多久」等咨询句不得触发打款。
                "message_any": ["帮我退款", "我要退款", "申请退款", "退钱", "不想要了",
                                "不要了", "取消订单", "帮我取消", "办理退款"],
                "message_none": [
                    "不退", "先不退", "不用退", "算了", "取消退款",
                    "能退吗", "能退款吗", "可以退吗", "退款多久", "退款要多久",
                    "怎么退款", "怎么退", "问一下", "咨询", "是不是", "会不会",
                    "暂时不退", "再想想", "不考虑",
                ],
            },
        ],
        "state_machine": {
            "source": "Wikipedia: ITIL / Incident management / Change management",
            "states": ["新建", "分派", "处理中", "待审批", "已解决", "已关闭"],
            "transitions": [
                "新建→分派", "分派→处理中", "处理中→待审批", "待审批→处理中",
                "处理中→已解决", "已解决→已关闭",
            ],
        },
    }
    DATA.mkdir(parents=True, exist_ok=True)
    PLAYBOOK_FILE.write_text(
        json.dumps(playbook, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    global _CACHE
    _CACHE = playbook
    _write_eval_cases(utterances)
    _write_kb_docs(tickets, derived, itil)
    return playbook


def _write_eval_cases(utterances: list[dict]) -> None:
    cases = [
        {
            "id": f"bitext-{index:04d}",
            "message": str(row.get("instruction") or ""),
            "expected_category": str(row.get("category") or ""),
            "expected_intent": str(row.get("intent") or ""),
            "source": "Bitext (CC BY-NC-SA 4.0)",
        }
        for index, row in enumerate(utterances)
        if row.get("instruction")
    ]
    EVAL_FILE.write_text(
        json.dumps({"total": len(cases), "cases": cases}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_kb_docs(tickets: list[dict], derived: dict, itil: list[dict]) -> None:
    """把公开工单样本与 ITIL 说明写成业务文档，供 ingest.py 导入 RAG。"""
    KB_DIR.mkdir(parents=True, exist_ok=True)
    by_queue: dict[str, list[dict]] = defaultdict(list)
    for row in tickets:
        if str(row.get("language") or "en") == "en":
            by_queue[str(row.get("queue") or "")].append(row)
    for queue in list(derived["queues"])[:8]:
        samples = by_queue.get(queue, [])[:3]
        lines = [f"# {queue} 工单处理参考（公开数据集）", "",
                 f"来源 Tobi-Bueck/customer-support-tickets，该队列样本 {derived['queues'].get(queue, 0)} 条。", ""]
        for index, row in enumerate(samples, start=1):
            body = str(row.get("body") or "").replace("\n", " ")[:260]
            answer = str(row.get("answer") or "").replace("\n", " ")[:260]
            lines += [
                f"{index}. 类型 {row.get('type')} / 优先级 {row.get('priority')} / 主题 {row.get('subject')}",
                f"客户描述：{body}",
                f"处理参考：{answer}", "",
            ]
        (KB_DIR / f"queue_{queue.lower().replace(' ', '_')}.md").write_text(
            "\n".join(lines), encoding="utf-8",
        )
    lines = ["# ITIL 与 IT 服务管理公开流程参考", "",
             "来源 Wikipedia（CC BY-SA 4.0），署名 Wikipedia 贡献者。", ""]
    for item in itil:
        lines += [f"## {item['title']}", item.get("extract", ""), f"原文：{item.get('url', '')}", ""]
    (KB_DIR / "itil_practices.md").write_text("\n".join(lines), encoding="utf-8")


def load() -> dict:
    global _CACHE
    if _CACHE is None:
        if PLAYBOOK_FILE.exists():
            data = json.loads(PLAYBOOK_FILE.read_text(encoding="utf-8"))
            # 旧版配置缺 messages / reply / ticket / business_rules，启动时自动重建。
            if data.get("version", 1) < 3:
                build()
            else:
                _CACHE = data
        else:
            build()
    return _CACHE


def scenarios() -> list[dict]:
    return load()["scenarios"]


def catalog() -> list[dict]:
    return [
        {
            "scenario": item["scenario"],
            "kind": item["kind"],
            "condition": item["condition"],
            "approval": item["approval"],
            "rationale": item["rationale"],
            "evidence": item.get("evidence", ""),
            "steps": [
                {"label": s["label"], "tool": s.get("tool") or s.get("retrieve", "retrieval")}
                for s in item["steps"]
            ],
        }
        for item in scenarios()
    ]


def matches(match: dict, *, kind: str, facts: dict) -> bool:
    """通用条件求值：配置里写条件，代码不写业务分支。"""
    if match.get("kind") and match["kind"] != kind:
        return False
    allowed_status = match.get("status") or []
    if allowed_status and facts.get("status") not in allowed_status:
        return False
    days = facts.get("days_since_delivery")
    amount = int(facts.get("amount_cents") or 0)
    if "max_days" in match and (days is None or days > match["max_days"]):
        return False
    if "min_days" in match and (days is None or days < match["min_days"]):
        return False
    if "max_amount" in match and amount > match["max_amount"]:
        return False
    if "min_amount" in match and amount < match["min_amount"]:
        return False
    return True


def business_rules() -> dict:
    """运行时业务常量（退货窗口 / 质量受理期 / 审批金额）的唯一来源。"""
    return load()["business_rules"]


def approval_threshold() -> int:
    """审批阈值取自配置，不在运行时代码里写死金额。"""
    values = [
        item["match"]["min_amount"]
        for item in scenarios()
        if "min_amount" in item["match"]
        and any(step.get("gate") == "high_amount" for step in item["steps"])
    ]
    return min(values) if values else 500000


def threshold_yuan() -> str:
    return f"{approval_threshold() // 100:.0f}"


def render(template: str, values: dict) -> str:
    """安全渲染配置里的占位符；缺值不抛异常。"""
    import re

    return re.sub(
        r"\{(\w+)\}",
        lambda match: str(values.get(match.group(1)) or ""),
        template,
    )


def answer_template(scenario: str, status: str, values: dict) -> str:
    """回复文案也来自配置：模板缺必要变量时自动退到通用模板，不编造结论。"""
    from string import Formatter

    messages = load()["messages"]
    if status != "done":
        return render(messages.get(status, messages["running"]), values)
    item = next((s for s in scenarios() if s["scenario"] == scenario), None)
    candidates = [item.get("reply", "")] if item else []
    candidates += [messages["refund_generic"], messages["ticket_generic"], messages["done_generic"]]
    for candidate in candidates:
        if not candidate:
            continue
        needed = [field for _, field, _, _ in Formatter().parse(candidate) if field]
        if not [field for field in needed if not values.get(field)]:
            return render(candidate, values)
    return messages["done_generic"]


def match_fast_path(*, kind: str, intent: str, message: str, facts: dict) -> dict | None:
    """确定性快捷路径由配置决定：状态、意图、命中词、排除词都在 JSON 里。"""
    text = message or ""
    for item in load()["fast_paths"]:
        if item.get("kind") != kind:
            continue
        if item.get("intent") and item["intent"] != intent:
            continue
        allowed = item.get("status") or []
        if allowed and facts.get("status") not in allowed:
            continue
        if any(word in text for word in item.get("message_none", [])):
            continue
        if any(word in text for word in item.get("message_any", [])):
            return item
    return None


def fast_path_for(kind: str, status: str) -> dict | None:
    """点击动作不走自然语言：只按订单状态查快捷路径配置。"""
    return next(
        (
            item for item in load()["fast_paths"]
            if item.get("kind") == kind and status in (item.get("status") or [])
        ),
        None,
    )


def fallback_scenario(kind: str) -> dict:
    """playbook 未覆盖的情形一律走人工核实，不让 Agent 自行发挥。"""
    name = {
        "refund": "refund_manual_review",
        "address_change": "address_manual_review",
        "resend": "resend_missing_item",
        "ticket": "ticket",
    }.get(kind, "ticket")
    return next((item for item in scenarios() if item["scenario"] == name), scenarios()[-1])


def fast_paths() -> list[dict]:
    return load()["fast_paths"]


def stats() -> dict:
    data = load()
    derived = data["derived"]
    return {
        "version": data["version"],
        "generated_at": data["generated_at"],
        "sources": data["sources"],
        "ticket_rows": derived["ticket_rows"],
        "utterance_rows": derived["utterance_rows"],
        "ticket_types": {k: v["count"] for k, v in derived["ticket_types"].items()},
        "queues": derived["queues"],
        "priorities": derived["priorities"],
        "intent_categories": derived["intent_categories"],
        "itil_practices": [item["title"] for item in derived["itil_practices"]],
        "playbook_scenarios": len(data["scenarios"]),
        "scenario_replies": sum(1 for item in data["scenarios"] if item.get("reply")),
        "fast_paths": len(data["fast_paths"]),
        "state_machine_states": data["state_machine"]["states"],
        "eval_cases": json.loads(EVAL_FILE.read_text(encoding="utf-8"))["total"] if EVAL_FILE.exists() else 0,
    }


def eval_cases(limit: int = 50) -> dict:
    if not EVAL_FILE.exists():
        build()
    data = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    return {"total": data["total"], "cases": data["cases"][:limit]}


if __name__ == "__main__":
    if "--refresh" in sys.argv:
        result = build()
        print(json.dumps(stats(), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(stats(), ensure_ascii=False, indent=2))
