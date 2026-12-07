"""P2 客户信号：不满与重复诉求的确定性检测，支撑主动接管。

客服翻车最贵的场景不是答错，而是客户已经连续三轮问同一件事、
语气已经变差，Agent 还在按标准话术走流程。这里的检测故意做成
规则而非模型：不满信号必须零漏报（宁可误报），且可解释、可审计。

detect() 的产出会：
1. 注入 Agent 的系统提示（先处理情绪，再处理事情，主动给转人工）；
2. 落进 decision，前端坐席视图亮出「不满」「重复诉求」标记；
3. 强信号（投诉/监管/差评威胁）直接建议转人工，不再兜圈子。
"""

from __future__ import annotations

import re

# 强信号：出现即建议转人工，不再尝试自助解决。
STRONG_RE = re.compile(
    r"投诉|315|工商|消协|监管部门|差评|曝光|骗子|举报|12315|黑猫"
)
# 弱信号：情绪变差，需要安抚与降级话术。
NEGATIVE_RE = re.compile(
    r"生气|火大|受不了|无语|太慢|太差|敷衍|踢皮球|耽误|浪费|拖|烦|失望|催"
)
_PUNCT = re.compile(r"[\s，。！？、,.!?~～了呢吗吧啊呀的]")

# 历史里最近多少条用户消息内查重复。
REPEAT_WINDOW = 8


def _normalize(text: str) -> str:
    return _PUNCT.sub("", (text or "").strip())


def detect(message: str, history: list[dict] | None = None) -> dict:
    """检测本轮消息的不满 / 重复信号。历史只看用户侧发言。"""
    body = (message or "").strip()
    strong = bool(body and STRONG_RE.search(body))
    negative = bool(body and (NEGATIVE_RE.search(body) or strong))

    normalized = _normalize(body)
    repeat_count = 0
    if normalized and history:
        for item in history:
            if item.get("role") != "user":
                continue
            past = _normalize(str(item.get("content") or ""))
            if not past:
                continue
            if past == normalized or (len(normalized) >= 6 and normalized in past):
                repeat_count += 1

    return {
        "dissatisfied": negative,
        "strong": strong,
        "repeat": repeat_count >= 1,
        "repeat_count": repeat_count,
        # 主动接管建议：强不满，或同一件事已重复两轮以上。
        "suggest_human": strong or repeat_count >= 2,
    }


def prompt_block(signals: dict) -> str:
    """把信号翻译成系统提示里的一段行为约束（无信号返回空串）。"""
    lines: list[str] = []
    if signals.get("dissatisfied"):
        lines.append(
            "【客户情绪信号】客户语气已出现不满。先真诚安抚并承认感受，"
            "再给具体解决动作；不要用模板腔，不要重复让客户等待。"
        )
    if signals.get("repeat"):
        lines.append(
            "【重复诉求信号】同一问题客户已不止问一次。绝不能再要一遍客户提供过的"
            "信息，直接基于已有结论推进，并主动给出明确的时间点或补偿路径。"
        )
    if signals.get("suggest_human"):
        lines.append(
            "【主动接管】客户已表达强烈不满或多次重复诉求。本轮回复末尾必须"
            "主动提出转人工（例如「我马上帮您转接人工专员优先处理」），"
            "并可直接通过 start_flow(kind=\"ticket\", category=\"complaint\") 升级工单。"
        )
    return "\n".join(lines)
