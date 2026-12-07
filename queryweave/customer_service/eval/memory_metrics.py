"""P1-1 记忆与承诺评测：承诺命中率、时效解析正确率、过期率。

回答口径（与笔记要求一一对应）：
1. 承诺命中率（commitment_hit_rate）：带时效表述的客服回复中，有多少能被
   台账确定性提取并落库——漏记的承诺就是失追的责任。
2. 时效解析正确率（deadline_ok_rate）：提取出的 deadline 与人工标注一致
   （工作日 / 小时 / 自然日 / 今天 / 明天）。
3. 过期率（expired_rate）：台账里过期未兑现承诺的占比（读库实时计算）。
4. 画像与台账规模：指定客户的画像事实条数与有效承诺条数。

离线可跑：python -m nanobot.customer_service.eval.memory_metrics
"""

from __future__ import annotations

import json

from queryweave.customer_service import commitments
from queryweave.customer_service.db import init_schema, session_scope
from queryweave.customer_service.models import CustomerFact

# (回复原文, 期望 kind 或 "-"，期望时效口径) —— 期望时效用模糊口径断言
# （"工作日"/"小时"/"天"/"今天"/"明天"/"无"），避免绝对时间抖动。
COMMITMENT_CASES: tuple[tuple[str, str, str], ...] = (
    ("退款已审核，将在 2 个工作日内到账，请您留意。", "refund_eta", "工作日"),
    ("专员会在 2 小时内联系您。", "reply", "小时"),
    ("好的，我们今天就安排补发，请您留意物流。", "ship", "今天"),
    ("最晚明天给您发货。", "ship", "明天"),
    ("发票将在 3 个工作日内开具。", "other", "工作日"),
    ("商品将于 3 天内送达。", "ship", "天"),
    ("这个问题我已经帮您登记了，请保持电话畅通。", "-", "无"),
    ("感谢您的理解，我们会持续改进。", "-", "无"),
)


def _unit_of(text: str, found: dict | None) -> str:
    if found is None:
        return ""
    if found.get("unit"):
        return str(found["unit"])
    if "今天" in text:
        return "今天"
    if "明天" in text:
        return "明天"
    return ""


def evaluate_commitment_extraction() -> dict:
    total = len(COMMITMENT_CASES)
    hits = 0
    kind_ok = 0
    kind_cases = 0
    deadline_ok = 0
    details: list[dict] = []
    for text, want_kind, want_unit in COMMITMENT_CASES:
        found_list = commitments.extract(text)
        got = found_list[0] if found_list else None
        should_find = want_kind != "-"
        hit = bool(found_list) == should_find
        if hit:
            hits += 1
        if should_find:
            kind_cases += 1
            if got is not None and got["kind"] == want_kind:
                kind_ok += 1
        unit = _unit_of(text, got)
        if want_unit == "无":
            ok = got is None
        else:
            ok = got is not None and want_unit in unit
        if ok:
            deadline_ok += 1
        details.append({
            "text": text, "want": want_kind, "got": (got or {}).get("kind", ""),
            "unit": unit, "hit": hit, "deadline_ok": ok,
        })
    return {
        "cases": total,
        "commitment_hit_rate": round(hits / total, 4),
        "kind_accuracy": round(kind_ok / kind_cases, 4) if kind_cases else 0.0,
        "deadline_ok_rate": round(deadline_ok / total, 4),
        "details": details,
    }


def evaluate(*, customer_id: str = "") -> dict:
    report = {
        "commitment_extraction": evaluate_commitment_extraction(),
        "ledger": commitments.stats(),
    }
    if customer_id:
        init_schema()
        with session_scope() as session:
            from sqlalchemy import func, select

            report["profile_facts_for_customer"] = session.scalar(
                select(func.count()).select_from(CustomerFact)
                .where(CustomerFact.customer_id == customer_id)
            ) or 0
        report["open_commitments_for_customer"] = len(commitments.open_for(customer_id=customer_id))
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2, default=str))
