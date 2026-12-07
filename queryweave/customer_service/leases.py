"""跨进程会话单飞：DB 租约替代进程内 asyncio.Lock。

多实例部署时进程内锁只能挡住自己进程里的并发，两个实例仍会同时跑同一
会话、交错写记忆与业务状态。这里用 cs_session_leases 的原子 UPSERT 抢租约：

- 只有「租约不存在 / 已过期 / 属于自己」时才抢得到；
- TTL 防止进程崩溃留下死锁；
- DB 不可用时自动退回进程内锁，保证演示/单实例仍可用。
"""

from __future__ import annotations

import asyncio
import os
import secrets
from datetime import UTC, datetime, timedelta

from sqlalchemy import text

from .db import init_schema, session_scope

_LOCKS: dict[str, asyncio.Lock] = {}
DEFAULT_TTL_SECONDS = 120
ACQUIRE_TIMEOUT_SECONDS = 90


def _local_lock(session_id: str) -> asyncio.Lock:
    lock = _LOCKS.get(session_id)
    if lock is None:
        lock = asyncio.Lock()
        _LOCKS[session_id] = lock
    return lock


def _try_acquire(session_id: str, owner: str, ttl: int) -> bool:
    now = datetime.now(UTC)
    expires = now + timedelta(seconds=ttl)
    with session_scope() as session:
        row = session.execute(
            text("""
                INSERT INTO cs_session_leases (session_id, owner, expires_at)
                VALUES (:sid, :owner, :expires)
                ON CONFLICT (session_id) DO UPDATE
                    SET owner = :owner, expires_at = :expires
                WHERE cs_session_leases.expires_at < :now
                   OR cs_session_leases.owner = :owner
                RETURNING session_id
            """).bindparams(sid=session_id, owner=owner, expires=expires, now=now)
        ).first()
        return row is not None


def _release(session_id: str, owner: str) -> None:
    with session_scope() as session:
        session.execute(
            text("DELETE FROM cs_session_leases WHERE session_id = :sid AND owner = :owner")
            .bindparams(sid=session_id, owner=owner)
        )


class SessionLease:
    """``async with session_lease(session_id):`` —— 抢不到就排队等待。"""

    def __init__(self, session_id: str, *, ttl: int = DEFAULT_TTL_SECONDS,
                 timeout: int = ACQUIRE_TIMEOUT_SECONDS):
        self.session_id = session_id or "anon"
        self.ttl = ttl
        self.timeout = timeout
        self.owner = secrets.token_hex(8)
        self.mode = "db"
        self._local = None

    async def __aenter__(self):
        if os.environ.get("NANOBOT_CS_LOCAL_LOCK") == "1":
            self.mode = "local"
        else:
            try:
                init_schema()
            except Exception:
                self.mode = "local"
        deadline = asyncio.get_running_loop().time() + self.timeout
        while True:
            if self.mode == "local":
                self._local = _local_lock(self.session_id)
                await self._local.acquire()
                return self
            try:
                if _try_acquire(self.session_id, self.owner, self.ttl):
                    return self
            except Exception:
                self.mode = "local"  # DB 故障：退回本进程锁，不阻塞客服
                continue
            if asyncio.get_running_loop().time() >= deadline:
                # 超时强制接管过期租约，避免一个挂死的请求永久堵住会话。
                self.mode = "forced"
                with session_scope() as session:
                    session.execute(
                        text("DELETE FROM cs_session_leases WHERE session_id = :sid")
                        .bindparams(sid=self.session_id)
                    )
                return self
            await asyncio.sleep(0.05)

    async def __aexit__(self, exc_type, exc, tb):
        if self.mode == "local" and self._local is not None:
            self._local.release()
            return
        if self.mode == "forced":
            return
        try:
            _release(self.session_id, self.owner)
        except Exception:
            pass


def session_lease(session_id: str, **kwargs) -> SessionLease:
    return SessionLease(session_id, **kwargs)
