"""P1-1 承诺台账：客服说出口的每一句时效承诺都变成可追踪的记录。

没有台账的承诺是"模型的话"；有台账的承诺才是"平台的责任"：
上一轮说"1-3 个工作日到账"，这一轮客户来问进度，档案里就有这笔
承诺、deadline 和是否过期——过期承诺必须先道歉、先核实，不许再
画一张新饼。提取是纯确定性正则，不经过模型，所以不会幻觉出承诺。
"""

from __future__ import annotations

import re
import secrets
from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from .db import init_schema, session_scope
from .models import Commitment

# (模式, kind, 时效解析)。顺序即优先级：一句话只记最具体的那条承诺。
_PATTERNS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"(\d+)\s*个?工作日[^。；\n]{0,12}?(到账|退回|退款|打款)"), "refund_eta"),
    (re.compile(r"(\d+)\s*个?工作日[^。；\n]{0,12}?(开具|开出发票|寄出|送达)"), "other"),
    (re.compile(r"(\d+)\s*小时[^。；\n]{0,10}?(响应|回复|联系|上门|取件)"), "reply"),
    (re.compile(r"(\d+)\s*小时[^。；\n]{0,10}?(发货|补发|寄出|重新发货)"), "ship"),
    (re.compile(r"(\d+)\s*天[^。；\n]{0,10}?(发货|补发|送达|到账)"), "ship"),
    (re.compile(r"今天[^。；\n]{0,8}(发货|补发|寄出)"), "ship"),
    (re.compile(r"明天[^。；\n]{0,8}(发货|补发|寄出)"), "ship"),
)

# 每句承诺原文的截取窗口，台账要存"原话"而不是模型复述。
_SENTENCE_SPLIT = re.compile(r"[。；\n]")


def _deadline_for(kind: str, amount: int | None, unit: str | None, matched_text: str) -> datetime | None:
    now = datetime.now(UTC)
    if "今天" in matched_text:
        return now.replace(hour=23, minute=59, second=0, microsecond=0)
    if "明天" in matched_text:
        base = now + timedelta(days=1)
        return base.replace(hour=23, minute=59, second=0, microsecond=0)
    if amount is None:
        return None
    if unit and "小时" in unit:
        return now + timedelta(hours=amount)
    # 工作日：按周一至周五推进到第 N 个工作日的 23:59。
    if unit and "工作日" in unit:
        days, cur = 0, now
        while days < amount:
            cur += timedelta(days=1)
            if cur.weekday() < 5:
                days += 1
        return cur.replace(hour=23, minute=59, second=0, microsecond=0)
    return now + timedelta(days=amount)


def extract(answer: str) -> list[dict]:
    """从回复原文提取承诺：返回 kind / text / deadline / amount。"""
    text = answer or ""
    found: list[dict] = []
    seen: set[str] = set()
    for pattern, kind in _PATTERNS:
        for match in pattern.finditer(text):
            fragment = match.group(0)
            # 承诺原文取整句：按句号/分号切开，找包含命中的那一句。
            sentence = next(
                (s for s in _SENTENCE_SPLIT.split(text) if fragment in s),
                fragment,
            ).strip()
            key = f"{kind}|{sentence[:80]}"
            if key in seen:
                continue
            seen.add(key)
            # 单位识别要先把"今天/明天"筛掉，否则"今天"里的"天"会被误当自然日。
            unit = next((u for u in ("个工作日", "工作日", "小时", "今天", "明天", "天") if u in fragment), None)
            amount = None
            amount_match = re.search(r"\d+", fragment)
            if amount_match and unit:
                amount = int(amount_match.group(0))
            found.append({
                "kind": kind,
                "text": sentence[:200],
                "deadline": _deadline_for(kind, amount, unit, fragment),
                "amount": amount,
                "unit": unit,
            })
    return found


def record(
    answer: str,
    *,
    order_no: str = "",
    customer_id: str = "",
    session_id: str = "",
) -> list[dict]:
    """把本轮回复中的承诺落库；同订单同原文的进行中承诺不重复记。

    返回新记录的摘要列表（含 commitment_no / deadline），供 decision
    透传到前端坐席视图与评测。
    """
    extracted = extract(answer)
    if not extracted:
        return []
    init_schema()
    recorded: list[dict] = []
    now = datetime.now(UTC)
    from .contracts import _CONDITIONAL_RE

    try:
        with session_scope() as session:
            for item in extracted:
                duplicate = session.scalar(
                    select(Commitment).where(
                        Commitment.order_no == order_no,
                        Commitment.text == item["text"],
                        Commitment.status == "open",
                    )
                )
                if duplicate is not None:
                    continue
                row = Commitment(
                    commitment_no=f"CM{now:%Y%m%d%H%M%S}{secrets.randbelow(900) + 100}",
                    order_no=order_no,
                    customer_id=customer_id,
                    session_id=session_id,
                    kind=item["kind"],
                    text=item["text"],
                    deadline=item["deadline"],
                    status="open",
                    conditional=bool(_CONDITIONAL_RE.search(item["text"])),
                )
                session.add(row)
                recorded.append({
                    "commitment_no": row.commitment_no,
                    "kind": item["kind"],
                    "text": item["text"],
                    "deadline": item["deadline"].isoformat() if item["deadline"] else "",
                })
    except Exception:
        return recorded
    return recorded


def mark_expired() -> int:
    """把过了 deadline 还 open 的承诺置为 expired，返回过期条数。"""
    init_schema()
    now = datetime.now(UTC)
    try:
        with session_scope() as session:
            rows = session.scalars(
                select(Commitment).where(
                    Commitment.status == "open",
                    Commitment.conditional.is_(False),
                    Commitment.deadline.is_not(None),
                    Commitment.deadline < now,
                )
            ).all()
            for row in rows:
                row.status = "expired"
                row.resolved_at = now
            return len(rows)
    except Exception:
        return 0


def open_for(*, customer_id: str = "", order_nos: list[str] | None = None) -> list[dict]:
    """某客户 / 某批订单名下仍然有效的承诺（档案与催办用）。"""
    if not customer_id and not order_nos:
        return []
    init_schema()
    try:
        with session_scope() as session:
            statement = select(Commitment).where(Commitment.status == "open")
            if customer_id and order_nos:
                from sqlalchemy import or_

                statement = statement.where(
                    or_(Commitment.customer_id == customer_id,
                        Commitment.order_no.in_(order_nos))
                )
            elif customer_id:
                statement = statement.where(Commitment.customer_id == customer_id)
            else:
                statement = statement.where(Commitment.order_no.in_(order_nos or []))
            rows = session.scalars(statement.order_by(Commitment.created_at.desc()).limit(20)).all()
            return [
                {
                    "commitment_no": row.commitment_no,
                    "order_no": row.order_no,
                    "kind": row.kind,
                    "text": row.text,
                    "deadline": row.deadline.isoformat() if row.deadline else "",
                    "status": row.status,
                    "conditional": bool(row.conditional),
                }
                for row in rows
            ]
    except Exception:
        return []


def stats() -> dict:
    """承诺台账体检：open / expired / fulfilled 分布与过期率（评测口径）。"""
    init_schema()
    try:
        with session_scope() as session:
            rows = session.scalars(select(Commitment)).all()
            total = len(rows)
            by_status: dict[str, int] = {}
            conditional = 0
            for row in rows:
                by_status[row.status] = by_status.get(row.status, 0) + 1
                if row.conditional:
                    conditional += 1
            closed = by_status.get("expired", 0) + by_status.get("fulfilled", 0)
            return {
                "total": total,
                "open": by_status.get("open", 0),
                "expired": by_status.get("expired", 0),
                "fulfilled": by_status.get("fulfilled", 0),
                "conditional": conditional,
                "expired_rate": round(by_status.get("expired", 0) / total, 4) if total else 0.0,
                "closed_rate": round(closed / total, 4) if total else 0.0,
            }
    except Exception:
        return {"total": 0, "open": 0, "expired": 0, "fulfilled": 0,
                "expired_rate": 0.0, "closed_rate": 0.0}
