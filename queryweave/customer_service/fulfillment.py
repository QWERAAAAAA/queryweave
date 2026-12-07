"""资金动作与话术解耦：查件状态机 + 履约单据 + 对账。

上线后最容易出事故的不是「答错」，而是「客服说了会给，系统其实没做」。
本模块把补发/退款/发券统一成可追踪的履约单据：

1. 疑似丢件只允许 ``open_case``（发起查件），不允许直接给钱；
2. 承运商回写 ``confirmed_lost`` 后，才允许 ``resolve_case`` 生成履约单；
3. 每个外部动作都有 pending/submitted/succeeded/failed 状态、幂等键、
   重试次数与 external_ref，``reconcile()`` 找出超时、失败、重复的单据；
4. 同订单拒绝重复理赔（已 succeeded 的 refund/resend 单据）。

外部系统目前是可注入的适配器（支持故障注入），接入 OMS/支付/券系统时
只需替换 ``_adapter``，业务流程不用改。
"""

from __future__ import annotations

import os
import secrets
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, or_, select

from .db import init_schema, session_scope
from .models import Fulfillment, LogisticsInvestigation

ACTIVE_CASE_STATUS = ("awaiting_carrier", "confirmed_lost")
OPEN_FULFILLMENT_STATUS = ("pending", "submitted", "failed")
RECONCILE_AFTER_MINUTES = 15


def _now() -> datetime:
    return datetime.now(UTC)


def _no(prefix: str) -> str:
    return f"{prefix}{_now():%Y%m%d%H%M%S}{secrets.randbelow(900) + 100}"


def _case_dict(row: LogisticsInvestigation) -> dict:
    return {
        "case_no": row.case_no, "order_no": row.order_no, "session_id": row.session_id,
        "carrier": row.carrier, "status": row.status, "resolution": row.resolution,
        "note": row.note, "confirmed": row.status == "confirmed_lost",
        "opened_at": row.opened_at.isoformat() if row.opened_at else "",
        "carrier_reply_at": row.carrier_reply_at.isoformat() if row.carrier_reply_at else "",
        "resolved_at": row.resolved_at.isoformat() if row.resolved_at else "",
    }


def _fulfillment_dict(row: Fulfillment) -> dict:
    return {
        "fulfillment_no": row.fulfillment_no, "order_no": row.order_no,
        "kind": row.kind, "status": row.status, "amount_cents": row.amount_cents,
        "external_ref": row.external_ref, "case_no": row.case_no,
        "attempts": row.attempts, "last_error": row.last_error,
        "reconciled": row.reconciled,
        "created_at": row.created_at.isoformat() if row.created_at else "",
        "updated_at": row.updated_at.isoformat() if row.updated_at else "",
    }


def open_case(order_no: str, *, session_id: str = "", reason: str = "",
              carrier: str = "") -> dict:
    """疑似丢件：只发起查件，幂等复用同订单未结案件，防重复立案。"""
    order_no = (order_no or "").strip().upper()
    if not order_no:
        return {"ok": False, "message": "缺少订单号。"}
    init_schema()
    with session_scope() as session:
        existing = session.scalar(
            select(LogisticsInvestigation).where(
                LogisticsInvestigation.order_no == order_no,
                LogisticsInvestigation.status.in_(ACTIVE_CASE_STATUS),
            )
        )
        if existing is not None:
            return {"ok": True, "reused": True, "case": _case_dict(existing),
                    "message": "该订单已有查件单在处理中，无需重复登记。"}
        key = f"investigation:{order_no}"
        taken = session.scalar(
            select(LogisticsInvestigation).where(LogisticsInvestigation.idempotency_key == key)
        )
        case = LogisticsInvestigation(
            case_no=_no("LC"), order_no=order_no, session_id=session_id,
            carrier=carrier, status="awaiting_carrier", note=reason[:300],
            idempotency_key=key if taken is None else f"{key}:{_no('r')}",
        )
        session.add(case)
        return {"ok": True, "reused": False, "case": _case_dict(case),
                "message": "查件单已登记，等承运商回复确认后再安排补发或退款。"}


def get_case(*, case_no: str = "", order_no: str = "") -> dict | None:
    init_schema()
    with session_scope() as session:
        row = None
        if case_no:
            row = session.scalar(
                select(LogisticsInvestigation).where(LogisticsInvestigation.case_no == case_no)
            )
        elif order_no:
            row = session.scalar(
                select(LogisticsInvestigation)
                .where(LogisticsInvestigation.order_no == order_no.upper())
                .order_by(LogisticsInvestigation.opened_at.desc())
            )
        return _case_dict(row) if row is not None else None


def carrier_reply(case_no: str, outcome: str, note: str = "") -> dict:
    """承运商回写：只有确认丢件才解锁资金动作。"""
    if outcome not in {"confirmed_lost", "not_lost"}:
        return {"ok": False, "message": "outcome 只能是 confirmed_lost 或 not_lost。"}
    init_schema()
    with session_scope() as session:
        case = session.scalar(
            select(LogisticsInvestigation).where(LogisticsInvestigation.case_no == case_no)
        )
        if case is None:
            return {"ok": False, "message": f"查件单 {case_no} 不存在。"}
        if case.status != "awaiting_carrier":
            return {"ok": False, "message": f"查件单当前状态 {case.status}，不可重复回写。"}
        case.status = outcome
        case.carrier_reply_at = _now()
        case.note = (case.note + f" | 承运商回执：{outcome} {note}"[:300])[:1000]
        return {"ok": True, "case": _case_dict(case),
                "message": "已确认丢件，可以安排补发或退款。" if outcome == "confirmed_lost"
                           else "承运商确认未丢件，查件单关闭，不产生资金动作。"}


def _adapter(
    *, kind: str, order_no: str, fulfillment_no: str,
    amount_cents: int, force_fail: bool,
) -> dict:
    """外部系统适配器：统一走 adapters 端口，mock 实现可注入失败。

    替换真实支付/承运商/券系统时只改 ``adapters._ADAPTERS``，本模块与流程
    引擎不用动——这就是「可替换边界」的落点。
    """
    from . import adapters

    result = adapters.submit_external(
        kind=kind, order_no=order_no, idempotency_key=fulfillment_no,
        amount_cents=amount_cents, force_fail=force_fail,
    )
    return result.as_dict()


def submit(*, kind: str, order_no: str, amount_cents: int = 0,
           case_no: str = "", force_fail: bool = False) -> dict:
    """发起履约动作：先落 pending 单据，再调外部系统，结果可重试可对账。"""
    if kind not in {"resend", "refund", "coupon"}:
        return {"ok": False, "message": f"未知履约类型 {kind}。"}
    init_schema()
    order_no = (order_no or "").strip().upper()
    key = f"fulfill:{kind}:{order_no}:{case_no}"
    with session_scope() as session:
        row = session.scalar(select(Fulfillment).where(Fulfillment.idempotency_key == key))
        if row is not None and row.status == "succeeded":
            return {"ok": True, "replayed": True, "fulfillment": _fulfillment_dict(row),
                    "message": "该履约动作已成功执行，不重复发起。"}
        if row is None:
            row = Fulfillment(
                fulfillment_no=_no("FL"), order_no=order_no, kind=kind,
                status="pending", amount_cents=amount_cents, case_no=case_no,
                idempotency_key=key,
            )
            session.add(row)
            session.flush()
        row.status = "submitted"
        row.attempts += 1
        row.updated_at = _now()
        number = row.fulfillment_no
    result = _adapter(kind=kind, order_no=order_no, fulfillment_no=number,
                      amount_cents=amount_cents, force_fail=force_fail)
    with session_scope() as session:
        row = session.scalar(select(Fulfillment).where(Fulfillment.fulfillment_no == number))
        row.updated_at = _now()
        if result["ok"]:
            row.status = "succeeded"
            row.external_ref = result["external_ref"]
            row.last_error = ""
        else:
            row.status = "failed"
            row.last_error = result["error"]
        final = _fulfillment_dict(row)
    return {"ok": result["ok"], "fulfillment": final,
            "message": "履约动作已提交成功。" if result["ok"]
                       else f"外部系统未确认（{result['error']}），单据保留待重试/人工兜底。"}


def retry(fulfillment_no: str) -> dict:
    init_schema()
    with session_scope() as session:
        row = session.scalar(
            select(Fulfillment).where(Fulfillment.fulfillment_no == fulfillment_no)
        )
        if row is None:
            return {"ok": False, "message": "履约单不存在。"}
        if row.status == "succeeded":
            return {"ok": True, "replayed": True, "fulfillment": _fulfillment_dict(row)}
        kind, order_no, amount, case_no = row.kind, row.order_no, row.amount_cents, row.case_no
    return submit(kind=kind, order_no=order_no, amount_cents=amount, case_no=case_no)


def resolve_case(case_no: str, resolution: str, amount_cents: int = 0) -> dict:
    """确认丢件后执行补发/退款，并自动落履约单据；拒绝重复理赔。"""
    if resolution not in {"resend", "refund"}:
        return {"ok": False, "message": "resolution 只能是 resend 或 refund。"}
    init_schema()
    with session_scope() as session:
        case = session.scalar(
            select(LogisticsInvestigation).where(LogisticsInvestigation.case_no == case_no)
        )
        if case is None:
            return {"ok": False, "message": "查件单不存在。"}
        if case.status != "confirmed_lost":
            return {"ok": False,
                    "message": f"查件单状态为 {case.status}，需承运商确认丢件后才能执行资金动作。"}
        paid = session.scalar(
            select(func.count()).select_from(Fulfillment).where(
                Fulfillment.order_no == case.order_no,
                Fulfillment.kind.in_(["resend", "refund"]),
                Fulfillment.status == "succeeded",
            )
        ) or 0
        if paid:
            return {"ok": False, "duplicate_claim": True,
                    "message": "该订单已有成功的补发/退款履约记录，拒绝重复理赔。"}
        order_no, session_id = case.order_no, case.session_id
    outcome = submit(kind=resolution, order_no=order_no,
                     amount_cents=amount_cents, case_no=case_no)
    if outcome.get("ok"):
        # 退款成功时同步发券（丢件确认的政策承诺），同样是履约单据。
        if resolution == "refund":
            submit(kind="coupon", order_no=order_no, amount_cents=1000, case_no=case_no)
        with session_scope() as session:
            case = session.scalar(
                select(LogisticsInvestigation).where(LogisticsInvestigation.case_no == case_no)
            )
            case.status = "resolved"
            case.resolution = resolution
            case.resolved_at = _now()
            final_case = _case_dict(case)
        return {"ok": True, "case": final_case, "fulfillment": outcome["fulfillment"]}
    return {"ok": False, "case": _case_dict(case) if case else None,
            "fulfillment": outcome.get("fulfillment"),
            "message": outcome.get("message", "履约失败，查件单保留可重试。")}


def reconcile() -> dict:
    """对账：找出卡住、失败、重复与未回执的单据。"""
    init_schema()
    cutoff = _now() - timedelta(minutes=RECONCILE_AFTER_MINUTES)
    with session_scope() as session:
        rows = session.scalars(select(Fulfillment)).all()
        stuck = [r.fulfillment_no for r in rows
                 if r.status in ("pending", "submitted") and (r.updated_at or _now()) < cutoff]
        failed = [r.fulfillment_no for r in rows if r.status == "failed"]
        succeeded = [r for r in rows if r.status == "succeeded"]
        keys: dict[str, int] = {}
        for r in succeeded:
            k = f"{r.order_no}:{r.kind}"
            keys[k] = keys.get(k, 0) + 1
        duplicates = {k: v for k, v in keys.items() if v > 1}
        unreconciled = sum(1 for r in succeeded if not r.reconciled)
        cases = session.scalars(
            select(LogisticsInvestigation).where(
                LogisticsInvestigation.status.in_(ACTIVE_CASE_STATUS)
            )
        ).all()
        return {
            "total_fulfillments": len(rows),
            "stuck": stuck, "failed": failed, "duplicate_success": duplicates,
            "unreconciled_succeeded": unreconciled,
            "open_cases": len(cases),
            "healthy": not (stuck or failed or duplicates),
        }


def mark_reconciled(fulfillment_no: str) -> dict:
    init_schema()
    with session_scope() as session:
        row = session.scalar(
            select(Fulfillment).where(Fulfillment.fulfillment_no == fulfillment_no)
        )
        if row is None:
            return {"ok": False, "message": "履约单不存在。"}
        row.reconciled = True
        row.updated_at = _now()
        return {"ok": True, "fulfillment": _fulfillment_dict(row)}


def metrics() -> dict:
    init_schema()
    with session_scope() as session:
        by_status = dict(session.execute(
            select(Fulfillment.status, func.count()).group_by(Fulfillment.status)
        ).all())
        cases = dict(session.execute(
            select(LogisticsInvestigation.status, func.count())
            .group_by(LogisticsInvestigation.status)
        ).all())
    return {"fulfillments_by_status": {str(k): v for k, v in by_status.items()},
            "cases_by_status": {str(k): v for k, v in cases.items()},
            "reconcile": reconcile()}
