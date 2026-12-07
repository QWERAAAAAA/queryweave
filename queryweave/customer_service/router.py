"""Intent routing: the deterministic half of the router graph.

Rules run first because support traffic is highly patterned — "订单到哪了"
should not cost a model call. Only when no rule fires confidently does the
router fall back to a tiny JSON completion, which keeps per-turn cost and
latency low and makes routing decisions reproducible in the audit record.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .llm import chat

ORDER_NO_RE = re.compile(r"\b(WA\d{8})\b", re.IGNORECASE)
PHONE_RE = re.compile(r"\b(1[3-9]\d{9})\b")

INTENTS = (
    "order_status",
    "logistics",
    "refund_eligibility",
    "refund_progress",
    "address_change",
    "invoice",
    "quality",
    "complaint",
    "policy_qa",
    "escalation",
    "chitchat",
)

_KEYWORDS: dict[str, tuple[str, ...]] = {
    "refund_progress": ("多久到账", "什么时候到账", "到账了吗", "退款进度", "退款到哪", "还没退",
                        "退的钱", "收到退款"),
    "refund_eligibility": ("能退吗", "可以退", "退货", "退款", "不想要了", "退掉", "七天", "无理由"),
    "logistics": ("物流", "快递", "到哪了", "发货", "签收", "运输", "派送", "没更新", "没收到"),
    "address_change": ("改地址", "地址改", "修改地址", "换地址", "地址填错", "收货地址"),
    "invoice": ("发票", "开票", "抬头", "税号", "专票"),
    "quality": ("质量", "坏了", "故障", "坏点", "不好用", "开不了机", "瑕疵", "破损",
                "补发", "缺发", "少发", "漏发", "错发", "发错", "寄错", "缺件", "少件", "漏装",
                "少了", "缺了"),
    "complaint": ("投诉", "差评", "太差", "生气", "无语", "骗人", "曝光"),
    "escalation": ("转人工", "找你们领导", "找你们主管", "主管", "专员", "客服主管", "投诉到", "12315"),
    "order_status": ("我的订单", "订单状态", "订单号", "订单详情", "订单", "买的", "下单", "加急"),
    "policy_qa": ("政策", "规定", "能不能", "可以吗", "怎么", "如何", "规则", "多久", "支持",
                  "保修", "谁出", "谁承担"),
}

# Specificity order, used to break score ties: a complaint about a defect is a
# defect, an escalation request is an escalation — never decided by dict order.
_PRIORITY: dict[str, int] = {
    intent: index for index, intent in enumerate((
        "escalation", "complaint", "quality", "address_change", "invoice",
        "refund_progress", "refund_eligibility", "order_status", "logistics",
        "policy_qa", "chitchat",
    ))
}

# "How do I / who pays / is it allowed" phrasing: without an order or phone to
# anchor it, such a message is asking about the rule, not about their order.
_QUESTION_RE = re.compile(
    r"[?？]|吗|怎么|如何|谁|多少|多久|几年|是否|收费"
    r"|能否|能不能|可否|可不可以|可以吗"
)

# Intents that answer a *specific* order's state, and therefore collapse into a
# policy question when the customer named no order and asked a general question.
_GENERAL_QUESTION_INTENTS = {
    "order_status", "logistics", "refund_eligibility", "address_change", "quality",
}

# Intents whose answer can be produced without any tool call.
_NO_TOOL_INTENTS = {"chitchat"}

# Pure greetings and acknowledgements: chitchat is itself the answer, so these
# must not fall through to the "unmatched question" policy branch.
_GREETING_RE = re.compile(
    r"^(你好|您好|在吗|在不在|有人吗|哈喽|hi|hello|hey|谢谢|多谢|感谢|好的|好|ok|嗯|收到)"
    r"[!！。.~～\s]*$",
    re.IGNORECASE,
)


# 账户级 / 平台级主题：与某笔具体订单无关，不该被引导去选订单，也不该
# 落到退款/物流等订单意图。命中后直接走 policy_qa，由知识库回答（0 token）。
_ACCOUNT_TOPICS: tuple[str, ...] = (
    "国家补贴", "国补", "以旧换新", "补贴", "活动优惠", "优惠券", "平台活动",
    "促销活动", "价保", "会员权益", "积分", "红包", "运费险", "平台政策",
)


def _looks_like_policy_question(text: str) -> bool:
    return bool(_QUESTION_RE.search(text or ""))


@dataclass
class RouteResult:
    intent: str
    confidence: float
    method: str  # rule | llm | fallback
    slots: dict = field(default_factory=dict)
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "intent": self.intent,
            "confidence": round(self.confidence, 4),
            "method": self.method,
            "slots": dict(self.slots),
            "reason": self.reason,
        }


# 商家发货行为责任词：漏发/缺发/少发/错发统一归 quality（运费商家承担）。
MERCHANT_FAULT_WORDS: tuple[str, ...] = (
    "补发", "缺发", "少发", "漏发", "错发", "发错", "寄错", "缺件", "少件", "漏装",
)


def extract_slots(text: str) -> dict:
    slots: dict = {}
    order = ORDER_NO_RE.search(text or "")
    if order:
        slots["order_no"] = order.group(1).upper()
    phone = PHONE_RE.search(text or "")
    if phone:
        slots["phone"] = phone.group(1)
    if any(word in (text or "") for word in ("质量", "坏", "破损", "故障", "瑕疵")):
        slots["reason"] = "quality"
    if any(word in (text or "") for word in MERCHANT_FAULT_WORDS):
        slots["reason"] = "quality"
    return slots


def route_by_rules(text: str, *, anchored: bool = False) -> RouteResult | None:
    text = text or ""
    # 账户级问题优先于任何订单意图：问「国家补贴怎么领」不该被当成退款诉求，
    # 也不该被带去选订单。规则直接判定，避免为此多花一次 LLM 路由调用。
    topic = next((word for word in _ACCOUNT_TOPICS if word in text), "")
    if topic:
        return RouteResult(
            "policy_qa", 0.93, "rule", extract_slots(text),
            reason=f"account_level_topic;keyword={topic}",
        )
    scores: dict[str, int] = {}
    for intent, words in _KEYWORDS.items():
        hits = [word for word in words if word in text]
        if hits:
            scores[intent] = len(hits) * 2 + sum(len(word) for word in hits) // 4

    slots = extract_slots(text)
    # ``anchored`` means the conversation already knows which order is meant —
    # "那能退吗" as a follow-up is about that order, not about the rule.
    anchored = anchored or "order_no" in slots or "phone" in slots

    if not scores:
        if _GREETING_RE.match(text.strip()):
            return RouteResult("chitchat", 0.9, "rule", slots, reason="greeting")
        # No vocabulary matched: a bare question is still answerable from the
        # knowledge base, everything else is worth the model's judgement.
        if _looks_like_policy_question(text):
            return RouteResult("policy_qa", 0.72, "rule", slots, reason="unmatched_question")
        return None

    # "退款多久到账" hits both refund intents; progress beats eligibility when
    # the user is clearly asking about an existing refund.
    if "refund_progress" in scores and scores["refund_progress"] >= 2:
        scores["refund_progress"] += 3
    # A defect is more specific than "I want my money back": it owns the branch,
    # because the return-eligibility check differs (quality policy, seller pays
    # freight) from a no-reason return.
    if "quality" in scores:
        scores["quality"] += 2

    intent = max(scores, key=lambda key: (scores[key], -_PRIORITY.get(key, 99)))

    if intent in _GENERAL_QUESTION_INTENTS and not anchored and _looks_like_policy_question(text):
        confidence = min(0.92, 0.62 + 0.04 * scores[intent])
        return RouteResult(
            "policy_qa", confidence, "rule", slots,
            reason=f"policy_question;keyword={intent};scores={scores}",
        )

    top = scores[intent]
    confidence = min(0.95, 0.55 + 0.08 * top)
    if intent in {"order_status", "logistics", "refund_eligibility", "refund_progress"} and anchored:
        confidence = min(0.97, confidence + 0.15)
    return RouteResult(intent, confidence, "rule", slots, reason=f"scores={scores}")


_ROUTER_PROMPT = """你是电商客服意图分类器。只输出 JSON，不要解释。
可选意图：{intents}
规则：
- 漏发/缺发/少发/错发/要求补发 → quality
- 问订单信息 → order_status
- 问快递/发货/到哪了 → logistics
- 问能否退货退款 → refund_eligibility
- 问退款到账时间/进度 → refund_progress
- 改收货地址 → address_change
- 发票 → invoice
- 商品故障/破损 → quality
- 不满/投诉 → complaint
- 明确要求人工/专员/监管 → escalation
- 问政策规则 → policy_qa
- 其他闲聊 → chitchat
输出格式：{{"intent":"...","confidence":0.0~1.0}}"""


def route_by_llm(text: str) -> RouteResult:
    prompt = _ROUTER_PROMPT.format(intents=", ".join(INTENTS))
    result = chat(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": (text or "")[:500]},
        ],
        temperature=0.0,
        max_tokens=80,
        timeout=25.0,
        response_format={"type": "json_object"},
    )
    if result.error or not result.text:
        return RouteResult("policy_qa", 0.4, "fallback", extract_slots(text), reason=result.error)
    try:
        data = json.loads(result.text)
        intent = str(data.get("intent") or "policy_qa")
        if intent not in INTENTS:
            intent = "policy_qa"
        confidence = float(data.get("confidence") or 0.55)
    except Exception as exc:
        return RouteResult("policy_qa", 0.4, "fallback", extract_slots(text), reason=str(exc)[:120])
    return RouteResult(intent, min(max(confidence, 0.0), 1.0), "llm", extract_slots(text))


def route(
    text: str,
    *,
    min_confidence: float = 0.7,
    allow_llm: bool = True,
    anchored: bool = False,
) -> RouteResult:
    """Route with rules first, LLM only when rules are unsure.

    ``anchored`` is set when the session already knows the customer or the order
    under discussion, so a follow-up like "那能退吗" keeps its order scope
    instead of collapsing into a generic policy question.
    """
    ruled = route_by_rules(text, anchored=anchored)
    if ruled is not None and ruled.confidence >= min_confidence:
        return ruled
    if not allow_llm:
        return ruled or RouteResult("policy_qa", 0.4, "fallback", extract_slots(text))
    llm_result = route_by_llm(text)
    if ruled is not None and llm_result.method == "fallback":
        return ruled
    return llm_result


def needs_tools(intent: str) -> bool:
    return intent not in _NO_TOOL_INTENTS
