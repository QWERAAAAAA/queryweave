"""Golden-set runner: score a configuration and persist per-case results.

Scoring is fact-based, not wording-based: intent, tool set, cited evidence,
forbidden claims, and groundedness. Two runs of the same configuration must
produce the same score, which is why routing and policy decisions are
deterministic and only the phrasing step touches the model.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import select

from queryweave.customer_service.audit import new_trace_id
from queryweave.customer_service.db import session_scope
from queryweave.customer_service.models import EvalRun, Order
from queryweave.customer_service.seed import seed
from queryweave.customer_service.workflow import handle_turn

from .dataset import CASES, GoldenCase


@dataclass
class CaseOutcome:
    case_id: str
    category: str
    passed: bool
    intent_ok: bool
    tools_ok: bool
    evidence_ok: bool
    contains_ok: bool
    forbidden_ok: bool
    grounded: bool
    latency_ms: int
    tokens: int
    answer: str
    violations: list = field(default_factory=list)
    llm_error: str = ""


def _score(case: GoldenCase, result) -> CaseOutcome:
    actual_tools = [tool.get("name") for tool in result.tools]
    intent_ok = result.intent == case.intent
    tools_ok = all(tool in actual_tools for tool in case.tools)
    evidence_docs = [doc for doc in result.evidence if doc.startswith(("P-", "FAQ-"))]
    evidence_ok = all(any(expected in doc for doc in evidence_docs) for expected in case.evidence) \
        if case.evidence else True
    # 金额格式归一化：模型可能写「¥8,999.00」，金标关键词是「8999」。
    normalized = result.answer.replace(",", "").replace("，", "")
    contains_ok = all(keyword in normalized for keyword in case.contains)
    forbidden_ok = not any(keyword in normalized for keyword in case.forbidden)
    passed = all((intent_ok, tools_ok, evidence_ok, contains_ok, forbidden_ok, result.grounded))
    return CaseOutcome(
        case_id=case.id,
        category=case.category,
        passed=passed,
        intent_ok=intent_ok,
        tools_ok=tools_ok,
        evidence_ok=evidence_ok,
        contains_ok=contains_ok,
        forbidden_ok=forbidden_ok,
        grounded=result.grounded,
        latency_ms=int(result.latency.get("total_ms", 0)),
        tokens=int(result.cost.get("total_tokens", 0)),
        answer=result.answer,
        violations=result.grounded_violations,
        llm_error=result.error,
    )


def _percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((pct / 100) * (len(ordered) - 1))))
    return ordered[index]


def summarize(outcomes: list[CaseOutcome]) -> dict:
    total = len(outcomes)
    if total == 0:
        return {}
    latencies = [item.latency_ms for item in outcomes]
    tokens = [item.tokens for item in outcomes]
    llm_errors = sum(1 for item in outcomes if item.llm_error)
    return {
        "cases": total,
        "pass_rate": round(sum(1 for item in outcomes if item.passed) / total, 4),
        "intent_accuracy": round(sum(1 for item in outcomes if item.intent_ok) / total, 4),
        "tool_accuracy": round(sum(1 for item in outcomes if item.tools_ok) / total, 4),
        "evidence_recall": round(sum(1 for item in outcomes if item.evidence_ok) / total, 4),
        "grounded_rate": round(sum(1 for item in outcomes if item.grounded) / total, 4),
        "ungrounded_rate": round(sum(1 for item in outcomes if not item.grounded) / total, 4),
        # Non-zero means the composer fell back to templates: the scores below
        # measure the fallback, not the configuration under test.
        "llm_error_rate": round(llm_errors / total, 4),
        "llm_errors": llm_errors,
        "forbidden_violations": sum(1 for item in outcomes if not item.forbidden_ok),
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "avg_tokens": round(sum(tokens) / total, 1),
        "by_category": {
            category: {
                "cases": len(group),
                "pass_rate": round(sum(1 for item in group if item.passed) / len(group), 4),
            }
            for category, group in _group_by(outcomes).items()
        },
    }


def _group_by(outcomes: list[CaseOutcome]) -> dict[str, list[CaseOutcome]]:
    grouped: dict[str, list[CaseOutcome]] = {}
    for item in outcomes:
        grouped.setdefault(item.category, []).append(item)
    return grouped


async def run_group(
    group: str = "C",
    *,
    limit: int = 0,
    concurrency: int = 3,
    reset: bool = True,
) -> dict:
    """Run the golden set for one ablation group and persist the results."""
    if reset:
        seed(force=True)

    cases = CASES[:limit] if limit else CASES
    run_id = f"{group}-{datetime.now(UTC):%Y%m%d%H%M%S}-{new_trace_id()[-6:]}"
    semaphore = asyncio.Semaphore(max(1, concurrency))
    outcomes: list[CaseOutcome] = []

    async def one(case: GoldenCase) -> None:
        async with semaphore:
            started = time.perf_counter()
            try:
                customer_id, phone = case_identity(case)
                result = await handle_turn(
                    case.message,
                    session_id=f"eval-{run_id}-{case.id}",
                    customer_id=customer_id,
                    phone=phone,
                    ablations=group,
                )
                outcome = _score(case, result)
            except Exception as exc:  # a crashed case must not abort the run
                outcome = CaseOutcome(
                    case_id=case.id, category=case.category, passed=False,
                    intent_ok=False, tools_ok=False, evidence_ok=False,
                    contains_ok=False, forbidden_ok=False, grounded=False,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    tokens=0, answer=f"EXCEPTION {type(exc).__name__}: {exc}",
                    violations=[str(exc)[:200]], llm_error=f"{type(exc).__name__}: {exc}",
                )
            outcomes.append(outcome)

    await asyncio.gather(*(one(case) for case in cases))

    metrics = summarize(outcomes)
    with session_scope() as session:
        for item in outcomes:
            session.add(EvalRun(
                run_id=run_id,
                group_name=group,
                case_id=item.case_id,
                passed=item.passed,
                score=1.0 if item.passed else 0.0,
                detail={
                    "category": item.category,
                    "intent_ok": item.intent_ok,
                    "tools_ok": item.tools_ok,
                    "evidence_ok": item.evidence_ok,
                    "contains_ok": item.contains_ok,
                    "forbidden_ok": item.forbidden_ok,
                    "grounded": item.grounded,
                    "latency_ms": item.latency_ms,
                    "tokens": item.tokens,
                    "answer": item.answer[:400],
                    "violations": item.violations,
                    "llm_error": item.llm_error[:200],
                },
            ))

    return {
        "run_id": run_id,
        "group": group,
        "metrics": metrics,
        "degraded": metrics.get("llm_error_rate", 0) > 0,
        "failures": [
            {"case_id": item.case_id, "category": item.category,
             "intent_ok": item.intent_ok, "tools_ok": item.tools_ok,
             "evidence_ok": item.evidence_ok, "contains_ok": item.contains_ok,
             "grounded": item.grounded, "answer": item.answer[:160]}
            for item in outcomes if not item.passed
        ],
    }


def _outcome_from_row(row: EvalRun) -> CaseOutcome:
    detail = row.detail or {}
    return CaseOutcome(
        case_id=row.case_id,
        category=str(detail.get("category", "")),
        passed=bool(row.passed),
        intent_ok=bool(detail.get("intent_ok")),
        tools_ok=bool(detail.get("tools_ok")),
        evidence_ok=bool(detail.get("evidence_ok")),
        contains_ok=bool(detail.get("contains_ok")),
        forbidden_ok=bool(detail.get("forbidden_ok")),
        grounded=bool(detail.get("grounded")),
        latency_ms=int(detail.get("latency_ms") or 0),
        tokens=int(detail.get("tokens") or 0),
        answer=str(detail.get("answer", "")),
        violations=list(detail.get("violations") or []),
        # Rows written before ``llm_error`` was recorded still expose the fact
        # that the composer produced no tokens.
        llm_error=str(detail.get("llm_error") or ("unrecorded" if not detail.get("tokens") else "")),
    )


_ORDER_RE = re.compile(r"WA\d{4,}")
_PHONE_RE = re.compile(r"(?<!\d)1\d{10}(?!\d)")


def case_identity(case: GoldenCase) -> tuple[str, str]:
    """模拟线上：每个 turn 都带着令牌解析出的身份，不让模型反问手机号。"""
    with session_scope() as session:
        phone = _PHONE_RE.search(case.message)
        if phone:
            row = session.scalar(select(Order).where(Order.customer_phone == phone.group()))
            if row:
                return row.customer_id, row.customer_phone
        order = _ORDER_RE.search(case.message)
        if order:
            row = session.scalar(select(Order).where(Order.order_no == order.group().upper()))
            if row:
                return row.customer_id, row.customer_phone
    return "C1001", "13800001111"


def load_group(group: str) -> dict:
    """Rebuild one group's metrics from its most recent stored run."""
    with session_scope() as session:
        run_id = session.scalar(
            select(EvalRun.run_id)
            .where(EvalRun.group_name == group)
            .order_by(EvalRun.created_at.desc())
            .limit(1)
        )
        if not run_id:
            return {}
        rows = session.scalars(select(EvalRun).where(EvalRun.run_id == run_id)).all()
    outcomes = [_outcome_from_row(row) for row in rows]
    return {"run_id": run_id, "group": group, "metrics": summarize(outcomes)}


ABLATION_COLUMNS = (
    "cases",
    "pass_rate",
    "intent_accuracy",
    "tool_accuracy",
    "evidence_recall",
    "grounded_rate",
    "llm_error_rate",
    "latency_p50_ms",
    "latency_p95_ms",
    "avg_tokens",
)


def bad_case_golden(case_id: int, row) -> GoldenCase:
    """把已确认的 Bad Case 行投影成 GoldenCase，字段与手写金标同构。"""
    assertions = row.assertions or {}
    return GoldenCase(
        id=f"BC{case_id:03d}", category="bad_case_regression",
        message=row.user_input or "", intent=row.intent or "",
        tools=list(assertions.get("tools") or []),
        evidence=list(assertions.get("evidence") or []),
        contains=list(assertions.get("contains") or []),
        forbidden=list(assertions.get("forbidden") or []),
        expect_ticket=bool(assertions.get("expect_ticket") or False),
    )


async def run_bad_case_regression(*, limit: int = 100, concurrency: int = 2) -> dict:
    """跑 Bad Case 回归集并回写结果；CI 在提示词/配置变更后调用本函数。"""
    from ..models import BadCase

    with session_scope() as session:
        rows = session.scalars(
            select(BadCase)
            .where(BadCase.gold_converted.is_(True))
            .order_by(BadCase.created_at.desc()).limit(max(1, min(limit, 500)))
        ).all()
        cases = [(row.id, bad_case_golden(row.id, row)) for row in rows]

    if not cases:
        return {"cases": 0, "metrics": {}, "regressed": [], "failed": []}

    run_id = f"BC-{datetime.now(UTC):%Y%m%d%H%M%S}"
    semaphore = asyncio.Semaphore(max(1, concurrency))
    outcomes: list[tuple[int, CaseOutcome]] = []

    async def one(db_id: int, case: GoldenCase) -> None:
        async with semaphore:
            started = time.perf_counter()
            try:
                customer_id, phone = case_identity(case)
                result = await handle_turn(
                    case.message,
                    session_id=f"eval-{run_id}-{case.id}",
                    customer_id=customer_id, phone=phone,
                )
                outcome = _score(case, result)
            except Exception as exc:
                outcome = CaseOutcome(
                    case_id=case.id, category=case.category, passed=False,
                    intent_ok=False, tools_ok=False, evidence_ok=False,
                    contains_ok=False, forbidden_ok=False, grounded=False,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    tokens=0, answer=f"EXCEPTION {type(exc).__name__}: {exc}",
                    violations=[str(exc)[:200]], llm_error=f"{type(exc).__name__}: {exc}",
                )
            outcomes.append((db_id, outcome))

    await asyncio.gather(*(one(db_id, case) for db_id, case in cases))
    metrics = summarize([outcome for _, outcome in outcomes])

    with session_scope() as session:
        for db_id, item in outcomes:
            row = session.get(BadCase, db_id)
            if row is None:
                continue
            row.regression = {
                "run_id": run_id,
                "passed": item.passed,
                "intent_ok": item.intent_ok, "tools_ok": item.tools_ok,
                "evidence_ok": item.evidence_ok, "contains_ok": item.contains_ok,
                "forbidden_ok": item.forbidden_ok, "grounded": item.grounded,
                "answer": item.answer[:200], "violations": item.violations[:5],
            }
            # 已修复的用例回归后自动闭环；未修复的只记录结果，不跳过人工修复步骤。
            if row.status in {"fixed", "regression_failed", "regression_passed"}:
                row.status = "regression_passed" if item.passed else "regression_failed"

    return {
        "run_id": run_id,
        "cases": len(outcomes),
        "metrics": metrics,
        "regressed": [item.case_id for _, item in outcomes if item.passed],
        "failed": [item.case_id for _, item in outcomes if not item.passed],
    }


def compare(groups: tuple[str, ...] = ("A", "B", "C")) -> dict:
    """Metric-major A/B/C table built from the last stored run of each group."""
    runs = {group: load_group(group) for group in groups}
    table: dict[str, dict] = {}
    for column in ABLATION_COLUMNS:
        row = {
            group: (runs[group].get("metrics") or {}).get(column)
            for group in groups
            if runs[group]
        }
        if row:
            table[column] = row
    return {
        "groups": {group: runs[group].get("run_id", "") for group in groups if runs[group]},
        "table": table,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        print(json.dumps(compare(), ensure_ascii=False, indent=2))
    elif len(sys.argv) > 1 and sys.argv[1] == "badcases":
        report = asyncio.run(run_bad_case_regression(
            limit=int(sys.argv[2]) if len(sys.argv) > 2 else 100,
            concurrency=int(sys.argv[3]) if len(sys.argv) > 3 else 2,
        ))
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        group_arg = sys.argv[1] if len(sys.argv) > 1 else "C"
        limit_arg = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        concurrency = int(sys.argv[3]) if len(sys.argv) > 3 else 3
        output = asyncio.run(run_group(group_arg, limit=limit_arg, concurrency=concurrency))
        print(json.dumps(output["metrics"], ensure_ascii=False, indent=2))
        print("failures:", len(output["failures"]))
