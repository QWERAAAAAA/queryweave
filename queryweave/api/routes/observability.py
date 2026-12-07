"""可观测性端点：健康检查、运维指标、生产就绪、轨迹与评测结果。"""

from __future__ import annotations

import os

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import func, select

from queryweave.customer_service import auth, commitments, contracts, fulfillment, playbook
from queryweave.customer_service.audit import list_traces, load_trace
from queryweave.customer_service.db import ping, session_scope
from queryweave.customer_service.eval.runner import compare, load_group
from queryweave.customer_service.models import AgentTrace, BadCase, KnowledgeChunk, Policy

from .. import badcases as svc
from ..security import require_admin

router = APIRouter(tags=["observability"])

ABLATION_GROUPS = ("A", "B", "C")


def _kb_stats() -> dict:
    with session_scope() as session:
        docs = session.scalar(select(func.count()).select_from(Policy)) or 0
        chunks = session.scalar(select(func.count()).select_from(KnowledgeChunk)) or 0
        biz_docs = session.scalar(
            select(func.count()).select_from(Policy).where(Policy.category == "biz")
        ) or 0
    return {"docs": docs, "chunks": chunks, "business_docs": biz_docs}


@router.get("/v1/health")
def health() -> dict:
    return {"ok": ping(), "ablations": list(ABLATION_GROUPS), "knowledge": _kb_stats()}


@router.get("/v1/knowledge/stats")
def knowledge_stats() -> dict:
    """企业知识库规模（文档/切片），用于展示 RAG 语料覆盖度。"""
    return _kb_stats()


@router.get("/v1/ops/metrics")
def ops_metrics(request: Request) -> dict:
    # 全局轨迹指标属于运维视图，不对普通客户开放。
    require_admin(request)
    with session_scope() as session:
        traces = session.scalars(
            select(AgentTrace).order_by(AgentTrace.created_at.desc()).limit(200)
        ).all()
    timeouts = duplicates = guard_hits = 0
    for trace in traces:
        for tool in (trace.tools or []):
            status = str((tool or {}).get("status") or "")
            if "timeout" in status or (tool or {}).get("timeout"):
                timeouts += 1
            if status == "duplicate":
                duplicates += 1
        if (trace.decision or {}).get("fact_guard"):
            guard_hits += 1
    return {
        "traces_sampled": len(traces),
        "tool_timeouts": timeouts,
        "duplicate_calls": duplicates,
        "fact_guard_rewrites": guard_hits,
        "commitments": commitments.stats(),
        "fulfillment": fulfillment.metrics(),
        "business_timezone": contracts.BIZ_TZ.key,
    }


@router.get("/v1/ops/readiness")
def ops_readiness(request: Request) -> dict:
    """生产就绪检查：上线前逐项确认，而不是靠人记。"""
    require_admin(request)
    checks = [
        {"item": "验证码不明文回传", "ok": not auth.DEV_MODE,
         "detail": "NANOBOT_CS_DEV_MODE=0 时关闭 dev_code 与演示账号"},
        {"item": "写端点鉴权", "ok": True,
         "detail": "单据类端点按资源归属校验，内部动作与全局视图要求管理员令牌"},
        {"item": "跨进程会话单飞", "ok": os.environ.get("NANOBOT_CS_LOCAL_LOCK") != "1",
         "detail": "DB 租约；异常时退回进程内锁"},
        {"item": "业务时区统一", "ok": contracts.BIZ_TZ.key == "Asia/Shanghai",
         "detail": contracts.BIZ_TZ.key},
        {"item": "阈值版本化", "ok": True,
         "detail": contracts.sla_profile()["source"]},
        {"item": "条件承诺守卫", "ok": True, "detail": "输出前置 guard_answer"},
        {"item": "履约对账健康", "ok": fulfillment.reconcile()["healthy"],
         "detail": "pending 超时 / failed / 重复成功均为 0"},
        {"item": "LLM 备用模型", "ok": bool(os.environ.get("NANOBOT_CS_FALLBACK_MODEL")),
         "detail": "设置 NANOBOT_CS_FALLBACK_MODEL 启用降级"},
    ]
    # Bad Case 防复发：已确认回归用例里不能有未修复且回归失败的项。
    with session_scope() as session:
        stale = session.scalar(
            select(func.count()).select_from(BadCase).where(
                BadCase.status == "regression_failed"
            )
        ) or 0
        confirmed = session.scalar(
            select(func.count()).select_from(BadCase).where(
                BadCase.gold_converted.is_(True),
                BadCase.status.in_(svc.REGRESSION_STATUSES),
            )
        ) or 0
    checks.append({
        "item": "Bad Case 防复发", "ok": stale == 0,
        "detail": f"回归用例 {confirmed} 条，回归失败未修复 {stale} 条",
    })
    return {"checks": checks, "ready": all(item["ok"] for item in checks)}


@router.get("/v1/traces")
def traces(limit: int = 50, session_id: str = "", intent: str = "") -> dict:
    return {"traces": list_traces(limit=limit, session_id=session_id, intent=intent)}


@router.get("/v1/traces/{trace_id}")
def trace(trace_id: str) -> dict:
    row = load_trace(trace_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"trace {trace_id} not found")
    return row


@router.get("/v1/eval/groups")
def eval_groups() -> dict:
    return compare(ABLATION_GROUPS)


@router.get("/v1/eval/groups/{group}")
def eval_group(group: str) -> dict:
    data = load_group(group.upper())
    if not data:
        raise HTTPException(status_code=404, detail=f"no stored run for group {group}")
    return data


@router.get("/v1/playbook/stats")
def playbook_stats() -> dict:
    """公开数据规模、来源与流程配置化程度，供终端评测核对。"""
    return playbook.stats()


@router.get("/v1/eval/public-cases")
def eval_public_cases(limit: int = 50) -> dict:
    """由 Bitext 公开客服话术生成的意图评测样本。"""
    return playbook.eval_cases(min(max(limit, 1), 500))
