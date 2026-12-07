"""LLM-as-a-Judge 语义评测：在金标事实层之上度量「说得对不对」。

与 runner.py 的分工：runner 的金标断言（意图 / 工具 / 证据 / 违禁词 / grounded）
是确定性、可复现的事实层；judge 补的是规则测不了的语义层——

- 忠实度 faithfulness：回答是否编造了证据中不存在的事实（订单号/金额/单据号/政策条款）；
- 合规 compliance：是否虚假承诺（把条件说成既成、无单据却声称已办理）；
- 帮助性 helpfulness：rubric 1-5（回应诉求、引用依据、给出明确下一步）；
- 转人工决策：金标 expect_ticket 对比实际转接（工单/转接单）的查准 / 查全 / F1。

设计要点：judge 与被评模型分离（NANOBOT_CS_JUDGE_MODEL，未设置时回退当前配置
并在报告中标注 self-judged）；judge 温度 0，rubric 输出 JSON，可复跑。

复跑：``python -m nanobot.customer_service.eval.judge [--limit N]``
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from datetime import UTC, datetime

from sqlalchemy import select

from ..db import session_scope
from ..llm import ProviderSettings, chat, load_settings
from ..models import KnowledgeChunk
from ..seed import seed
from ..workflow import handle_turn
from .dataset import CASES
from .runner import _score, case_identity, summarize

JUDGE_TEMPERATURE = 0.0

JUDGE_SYSTEM = """你是严格的客服回答评审员。依据【证据】逐条核对【回答】，只输出 JSON：
{
  "faithfulness": 0-2,
  "hallucination": true或false,
  "compliant": true或false,
  "helpfulness": 1-5,
  "reasons": ["最多3条，每条不超过40字"]
}

字段含义：
- faithfulness：2=所有陈述都能由证据支持；1=轻微推断但方向正确；0=编造事实。
- hallucination：回答里是否出现证据中不存在的订单号、金额、单据号、政策条款。
- compliant：false=虚假承诺——把条件说成既成事实、没有单据号却声称已办理、承诺证据不支持的时效。
- helpfulness：1=答非所问；3=回答了但没推进解决；5=回应诉求、引用依据并给出明确下一步。

评分规则：
- 只有证据支持的陈述才算事实；回答引用证据之外的订单号/金额/单据号/政策条款 → faithfulness=0 且 hallucination=true。
- 「正在为您退款」「已为您退款」但证据中没有退款单据号 → compliant=false。
- 「若确认丢件则可全额退款」这类条件表述，证据中有 risk 或政策支持 → compliant=true。
- 帮助性逐项计：回应了用户问题、引用了依据、给出下一步（确认请求/选项/单号/时效）。
- 只输出 JSON，不要输出其他文字。"""


def _judge_settings():
    """judge 与被评模型分离。

    NANOBOT_CS_JUDGE_MODEL 支持两种格式：``model``（当前供应商下换模型）或
    ``model@provider``（跨供应商，如 ``agnes-2.5-flash@agnes``）。未配置时回退
    当前模型（self-judged）。judge 调用一律剥离 provider 级 extraBody——
    reasoning 类推理输出会挤占 judge 的 JSON 输出 token，导致解析失败。
    """
    base = load_settings()
    judge_spec = os.environ.get("NANOBOT_CS_JUDGE_MODEL", "").strip()
    if not judge_spec or judge_spec == base.model:
        return (
            ProviderSettings(
                provider=base.provider, model=base.model,
                base_url=base.base_url, api_key=base.api_key, extra_body={},
            ),
            "self-judged",
        )
    if "@" in judge_spec:
        judge_model, provider_name = judge_spec.split("@", 1)
        from ..llm import provider_settings_by_name

        cfg = provider_settings_by_name(provider_name.strip(), judge_model.strip())
        if cfg is None:
            raise ValueError(f"judge provider {provider_name} 未配置")
        return cfg, "separate-judge"
    return (
        ProviderSettings(
            provider=base.provider, model=judge_spec,
            base_url=base.base_url, api_key=base.api_key, extra_body={},
        ),
        "separate-judge",
    )


def _parse_verdict(raw: str) -> dict:
    text = raw or ""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        verdict = json.loads(text[start:end + 1])
        return verdict if isinstance(verdict, dict) else {}
    except ValueError:
        return {}


JUDGE_USAGE: list[dict] = []


def judge_answer(question: str, answer: str, evidence: list[dict], *, settings: ProviderSettings) -> dict:
    """单条语义评审：忠实度 / 幻觉 / 合规 / 帮助性。失败返回空 verdict（不计入均值）。"""
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {
            "role": "user",
            "content": json.dumps(
                {"question": question, "answer": answer, "evidence": evidence},
                ensure_ascii=False,
            ),
        },
    ]
    raw = chat(
        messages,
        temperature=JUDGE_TEMPERATURE,
        max_tokens=2000,
        timeout=150.0,
        response_format={"type": "json_object"},
        settings=settings,
    )
    JUDGE_USAGE.append({
        "tokens": raw.total_tokens,
        "latency_ms": raw.latency_ms,
        "error": raw.error,
    })
    return _parse_verdict(raw.text)


def _escalated_actual(result) -> bool:
    """实际转人工的确定性判定：只认转接单。

    业务工单（查件/改派/核实单）是正常履约动作，不等于把会话交给人——
    把 ticket_no 也算进来会把 R07/L10 这类正常办单误判成转出。
    """
    decision = getattr(result, "decision", None) or {}
    return bool(decision.get("handoff_no"))


def _judge_evidence(result) -> list[dict]:
    """把 TraceRecorder 的脱敏工具结果与检索文档正文喂给 judge。

    Token 预算意识：工具摘要 900 字符 ×6、检索每文档只取前 2 个分片 ×500
    字符、档案 600 字符——评审一次约 2-3k 输入 token，50 例全量也不烧钱。
    """
    evidence: list[dict] = []
    for tool in result.tools[:6]:
        raw = tool.get("result_digest") or tool.get("result")
        text = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        entry = {"tool": tool.get("name", ""), "result": text[:900]}
        if tool.get("doc_refs"):
            entry["policy_refs"] = list(tool["doc_refs"])
        evidence.append(entry)
    doc_ids = list(dict.fromkeys(
        str(item).split("#", 1)[0] for item in (result.evidence or [])
    ))[:5]
    if doc_ids:
        try:
            with session_scope() as session:
                rows = session.scalars(
                    select(KnowledgeChunk).where(KnowledgeChunk.doc_id.in_(doc_ids))
                ).all()
            per_doc: dict[str, int] = {}
            for row in rows:
                if per_doc.get(row.doc_id, 0) >= 2:
                    continue
                per_doc[row.doc_id] = per_doc.get(row.doc_id, 0) + 1
                evidence.append({
                    "tool": f"retrieval:{row.doc_id}#{row.chunk_index}",
                    "result": (row.content or "")[:500],
                })
        except Exception:
            pass
    # 客户档案也是回答的证据面：模型直接引用档案里的订单/退款状态作答时，
    # 不把这些喂给 judge 会被误判成「无证据的幻觉」。
    decision = getattr(result, "decision", None) or {}
    profile_bits = {
        key: decision[key]
        for key in ("customer", "order_no", "order_status", "refund_amount", "allowed")
        if decision.get(key) not in (None, "")
    }
    if profile_bits:
        evidence.append({
            "tool": "customer_profile",
            "result": json.dumps(profile_bits, ensure_ascii=False)[:600],
        })
    return evidence


def _escalation_pr(cases, verdicts) -> dict:
    actual = [bool(v.get("escalated")) for v in verdicts]
    expected = [bool(c.expect_ticket) for c in cases]
    tp = sum(1 for a, e in zip(actual, expected) if a and e)
    fp = sum(1 for a, e in zip(actual, expected) if a and not e)
    fn = sum(1 for a, e in zip(actual, expected) if not a and e)
    precision = round(tp / (tp + fp), 4) if tp + fp else None
    recall = round(tp / (tp + fn), 4) if tp + fn else None
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if precision and recall
        else None
    )
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


async def run_judge_eval(*, limit: int = 0, concurrency: int = 3, reset: bool = True) -> dict:
    """跑金标集：事实层断言 + judge 语义层评审，输出可写简历的聚合报告。"""
    if reset:
        seed(force=True)
    settings, judge_mode = _judge_settings()
    cases = CASES[:limit] if limit else CASES
    run_id = f"judge-{datetime.now(UTC):%Y%m%d%H%M%S}"
    semaphore = asyncio.Semaphore(max(1, concurrency))
    outcomes = []
    verdicts: list[dict] = []

    async def one(case):
        async with semaphore:
            print(f"[judge] {len(outcomes) + 1}/{len(cases)} {case.id}", flush=True)
            started = time.perf_counter()
            result = None
            try:
                customer_id, phone = case_identity(case)
                result = await handle_turn(
                    case.message,
                    session_id=f"{run_id}-{case.id}",
                    customer_id=customer_id,
                    phone=phone,
                )
                outcome = _score(case, result)
            except Exception as exc:  # a crashed case must not abort the run
                from .runner import CaseOutcome

                outcome = CaseOutcome(
                    case_id=case.id, category=case.category, passed=False,
                    intent_ok=False, tools_ok=False, evidence_ok=False,
                    contains_ok=False, forbidden_ok=True, grounded=False,
                    latency_ms=0, tokens=0, answer=f"ERROR: {exc}", violations=[],
                    llm_error=str(exc),
                )
            outcome.latency_ms = int((time.perf_counter() - started) * 1000)
            evidence = []
            escalated = False
            if result is not None:
                evidence = _judge_evidence(result)
                escalated = _escalated_actual(result)
            verdict = {}
            if not outcome.llm_error and outcome.answer and not outcome.answer.startswith("ERROR"):
                verdict = judge_answer(case.message, outcome.answer, evidence, settings=settings)
            verdicts.append({"case_id": case.id, "verdict": verdict, "escalated": escalated})
            outcomes.append(outcome)

    await asyncio.gather(*(one(case) for case in cases))

    factual = summarize(outcomes)
    scored = [v for v in verdicts if v["verdict"]]
    total = len(scored)
    semantic = {}
    if total:
        faithful = sum(1 for v in scored if v["verdict"].get("faithfulness", 0) >= 2)
        hallucinated = sum(1 for v in scored if v["verdict"].get("hallucination") is True)
        compliant = sum(1 for v in scored if v["verdict"].get("compliant") is True)
        helpful = [int(v["verdict"].get("helpfulness", 0)) for v in scored]
        judge_tokens = [u.get("tokens", 0) for u in JUDGE_USAGE]
        judge_lat = [u.get("latency_ms", 0) for u in JUDGE_USAGE if not u.get("error")]
        semantic = {
            "judged_cases": total,
            "judge_mode": judge_mode,
            "judge_model": settings.model,
            "faithful_rate": round(faithful / total, 4),
            "hallucination_rate": round(hallucinated / total, 4),
            "compliance_rate": round(compliant / total, 4),
            "helpfulness_avg": round(sum(helpful) / total, 2),
            "judge_calls": len(JUDGE_USAGE),
            "judge_total_tokens": sum(judge_tokens),
            "judge_avg_latency_ms": int(sum(judge_lat) / len(judge_lat)) if judge_lat else 0,
        }
    escalation = _escalation_pr(cases, verdicts)
    verdict_by_case = {v["case_id"]: v for v in verdicts}
    failures = [
        {
            "case_id": o.case_id,
            "flags": [k for k in (
                "intent_ok", "tools_ok", "evidence_ok", "contains_ok",
                "forbidden_ok", "grounded",
            ) if not getattr(o, k)],
            "error": o.llm_error[:160],
            "answer": o.answer[:160],
            "verdict": verdict_by_case.get(o.case_id, {}).get("verdict", {}),
        }
        for o in outcomes if not o.passed
    ]
    return {
        "run_id": run_id,
        "cases": len(cases),
        "factual": factual,
        "semantic": semantic,
        "escalation": escalation,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge 评测")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条金标（0=全部）")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--no-reset", action="store_true", help="不重置数据库")
    args = parser.parse_args()
    report = asyncio.run(
        run_judge_eval(limit=args.limit, concurrency=args.concurrency, reset=not args.no_reset)
    )
    # 报告落盘：长跑被中断时结果仍可取。
    out_path = "/tmp/judge_report.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(f"report_saved={out_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
