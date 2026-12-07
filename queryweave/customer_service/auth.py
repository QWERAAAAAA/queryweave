"""用户认证：手机号 + 验证码（演示通道）→ 会话令牌 → 客户身份绑定。

安全约束（本轮已落地）：
1. 验证码只存 HMAC 摘要，不落明文；一次性消费，5 分钟过期；
2. 发送限流：冷却窗口 + 每小时上限（防短信轰炸/枚举）；
3. 撞码锁定：同一手机号连续失败达阈值即锁定，跨进程一致（DB 记录）。

服务端以令牌里的 customer_id 为准，忽略请求体里可能伪造的 customer_id，
避免未登录/越权查看他人订单。生产环境把 _send_code 换成短信网关、把
dev_code 从响应里删掉、令牌改短时 JWT 即可。
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from datetime import UTC, datetime, timedelta

from sqlalchemy import case, func, select

from .db import init_schema, session_scope
from .models import AuthCode, AuthSession, AuthThrottle, Order

CHALLENGE_TTL_SECONDS = 300
SESSION_TTL_SECONDS = 8 * 3600
# 发送冷却 / 每小时上限 / 验证失败锁定：全部走环境变量，便于压测时放宽。
CHALLENGE_COOLDOWN_SECONDS = int(os.environ.get("NANOBOT_CS_AUTH_COOLDOWN_SECONDS", "30") or "30")
CHALLENGE_HOURLY_LIMIT = int(os.environ.get("NANOBOT_CS_AUTH_HOURLY_LIMIT", "10") or "10")
VERIFY_MAX_FAILURES = int(os.environ.get("NANOBOT_CS_AUTH_MAX_FAILURES", "5") or "5")
VERIFY_LOCK_SECONDS = int(os.environ.get("NANOBOT_CS_AUTH_LOCK_SECONDS", "300") or "300")
_AUTH_SECRET = os.environ.get("NANOBOT_CS_AUTH_SECRET", "nanobot-dev-secret").encode("utf-8")


def _code_hash(phone: str, code: str) -> str:
    """验证码只存 HMAC 摘要；同一手机号+验证码必然得到同一摘要。"""
    digest = hmac.new(_AUTH_SECRET, f"{phone}:{code}".encode("utf-8"), hashlib.sha256)
    return digest.hexdigest()[:16]

# 演示模式默认开：challenge 明文回传验证码、开放演示账号。
# 生产部署必须设 NANOBOT_CS_DEV_MODE=0，并接真实短信网关与短时 JWT。
DEV_MODE = os.environ.get("NANOBOT_CS_DEV_MODE", "1") == "1"

# 演示账号默认全量开放；NANOBOT_CS_DEMO_LIMIT 可收窄（0 表示不限制）。
DEMO_ACCOUNT_LIMIT = int(os.environ.get("NANOBOT_CS_DEMO_LIMIT", "0") or "0")
_DEMO_ACTIONABLE = ("paid", "pending", "shipped", "refunding")


def _send_code(phone: str, code: str) -> None:
    """演示通道：不真的发短信，验证码随响应返回供终端验证。"""
    return None


def demo_accounts(limit: int | None = None) -> list[dict]:
    """演示账号（仅 DEV_MODE；按手机号去重，有待办订单的排前面）。

    旧实现是 distinct(三元组).limit(12)，既只给 12 个账号，又会让共用手机号
    出现两次。这里按手机号聚合成「一个号码 = 一个可登录账号」，并与
    _account_for_phone 用同一个最小 customer_id，保证下拉与登录解析一致。
    """
    if not DEV_MODE:
        return []
    cap = DEMO_ACCOUNT_LIMIT if limit is None else limit
    init_schema()
    with session_scope() as session:
        rows = session.execute(
            select(
                Order.customer_phone,
                func.min(Order.customer_id).label("customer_id"),
                func.count(Order.id).label("orders"),
                func.sum(case((Order.status.in_(_DEMO_ACTIONABLE), 1), else_=0)).label("actionable"),
            )
            .where(Order.customer_phone.isnot(None), Order.customer_phone != "")
            .group_by(Order.customer_phone)
        ).all()
        names = dict(session.execute(
            select(Order.customer_id, func.min(Order.customer_name))
            .group_by(Order.customer_id)
        ).all())
    accounts = [
        {
            "customer_id": row.customer_id,
            "customer_name": names.get(row.customer_id) or row.customer_id,
            "phone": row.customer_phone,
            "orders": int(row.orders or 0),
            "actionable": int(row.actionable or 0),
        }
        for row in rows
    ]
    accounts.sort(key=lambda item: (-item["actionable"], item["phone"]))
    return accounts[:cap] if cap > 0 else accounts


def _account_for_phone(phone: str, session=None) -> dict | None:
    """一个手机号只解析出一个账号，排序确定，challenge 与 verify 必须共用它。"""
    statement = (
        select(Order.customer_id, Order.customer_name)
        .where(Order.customer_phone == phone)
        .order_by(Order.customer_id)
        .limit(1)
    )
    if session is None:
        with session_scope() as own:
            row = own.execute(statement).first()
    else:
        row = session.execute(statement).first()
    if row is None:
        return None
    return {"customer_id": row[0], "customer_name": row[1]}


def challenge(phone: str) -> dict:
    phone = (phone or "").strip()
    customer = _account_for_phone(phone)
    if customer is None:
        return {"ok": False, "message": "该手机号名下没有订单，无法登录。"}
    now = datetime.now(UTC)
    init_schema()
    with session_scope() as session:
        # 发送限流：冷却窗口 + 每小时上限，防止短信轰炸与验证码枚举。
        latest = session.scalar(
            select(AuthCode.created_at)
            .where(AuthCode.phone == phone)
            .order_by(AuthCode.created_at.desc())
            .limit(1)
        )
        if latest is not None:
            latest = latest.replace(tzinfo=UTC) if latest.tzinfo is None else latest
            wait = CHALLENGE_COOLDOWN_SECONDS - int((now - latest).total_seconds())
            if wait > 0:
                return {
                    "ok": False, "retry_after": wait,
                    "message": f"验证码发送过于频繁，请 {wait} 秒后再试。",
                }
        recent = session.scalar(
            select(func.count()).select_from(AuthCode).where(
                AuthCode.phone == phone,
                AuthCode.created_at >= now - timedelta(hours=1),
            )
        ) or 0
        if recent >= CHALLENGE_HOURLY_LIMIT:
            return {
                "ok": False, "retry_after": 3600,
                "message": "该手机号验证码请求次数过多，请稍后再试。",
            }
        code = f"{secrets.randbelow(1000000):06d}"
        session.add(AuthCode(
            phone=phone,
            code=_code_hash(phone, code),
            expires_at=now + timedelta(seconds=CHALLENGE_TTL_SECONDS),
        ))
    _send_code(phone, code)
    response = {"ok": True, "phone": phone, "expires_in": CHALLENGE_TTL_SECONDS}
    if DEV_MODE:
        response["dev_code"] = code
    return response


def verify(phone: str, code: str) -> dict:
    phone, code = (phone or "").strip(), (code or "").strip()
    now = datetime.now(UTC)
    init_schema()
    with session_scope() as session:
        # 撞码锁定：同一手机号连续失败达到阈值后锁定一段时间（跨进程一致）。
        throttle = session.get(AuthThrottle, phone)
        if throttle is not None and throttle.locked_until is not None:
            locked_until = throttle.locked_until
            locked_until = locked_until.replace(tzinfo=UTC) if locked_until.tzinfo is None else locked_until
            if locked_until > now:
                retry = int((locked_until - now).total_seconds())
                return {
                    "ok": False, "retry_after": retry,
                    "message": f"验证码尝试次数过多，请 {retry} 秒后再试。",
                }
        row = session.scalar(
            select(AuthCode)
            .where(
                AuthCode.phone == phone,
                AuthCode.code == _code_hash(phone, code),
                AuthCode.consumed.is_(False),
            )
            .order_by(AuthCode.created_at.desc())
        )
        if row is None or row.expires_at.replace(tzinfo=UTC) < now:
            if throttle is None:
                throttle = AuthThrottle(phone=phone, failures=0, window_start=now)
                session.add(throttle)
            window_start = throttle.window_start
            window_start = window_start.replace(tzinfo=UTC) if window_start.tzinfo is None else window_start
            if (now - window_start).total_seconds() > VERIFY_LOCK_SECONDS:
                throttle.failures, throttle.window_start = 0, now
            throttle.failures += 1
            if throttle.failures >= VERIFY_MAX_FAILURES:
                throttle.locked_until = now + timedelta(seconds=VERIFY_LOCK_SECONDS)
                throttle.failures = 0
                throttle.window_start = now
            return {"ok": False, "message": "验证码错误或已过期。"}
        row.consumed = True
        if throttle is not None:
            session.delete(throttle)
        customer = _account_for_phone(phone, session=session)
        if customer is None:
            return {"ok": False, "message": "账号不存在。"}
        token = secrets.token_urlsafe(32)
        session.add(AuthSession(
            token=token,
            phone=phone,
            customer_id=customer["customer_id"],
            expires_at=now + timedelta(seconds=SESSION_TTL_SECONDS),
        ))
    return {
        "ok": True,
        "token": token,
        "phone": phone,
        "customer_id": customer["customer_id"],
        "customer_name": customer["customer_name"],
        "expires_in": SESSION_TTL_SECONDS,
    }


def resolve(token: str) -> dict | None:
    """校验令牌；返回绑定的客户身份，过期/无效返回 None。"""
    token = (token or "").strip()
    if not token:
        return None
    init_schema()
    with session_scope() as session:
        row = session.scalar(
            select(AuthSession).where(
                AuthSession.token == token,
                AuthSession.expires_at > datetime.now(UTC),
            )
        )
        if row is None:
            return None
        return {
            "token": row.token,
            "phone": row.phone,
            "customer_id": row.customer_id,
            "expires_at": row.expires_at.isoformat(),
        }


def logout(token: str) -> dict:
    token = (token or "").strip()
    init_schema()
    with session_scope() as session:
        row = session.scalar(select(AuthSession).where(AuthSession.token == token))
        if row is not None:
            session.delete(row)
    return {"ok": True}
