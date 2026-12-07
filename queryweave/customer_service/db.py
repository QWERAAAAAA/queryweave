"""Postgres connection for the customer-service domain.

nanobot's own session store stays on SQLite; this module owns the business /
audit / eval store only. Override the DSN with ``NANOBOT_CS_DSN``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from .models import Base

DEFAULT_DSN = "postgresql+psycopg:///nanobot_biz"

_engine = None
_session_factory: sessionmaker[Session] | None = None


def dsn() -> str:
    return os.environ.get("NANOBOT_CS_DSN", DEFAULT_DSN)


def get_engine():
    global _engine
    if _engine is None:
        _engine = create_engine(dsn(), pool_pre_ping=True, pool_size=5, max_overflow=5)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(bind=get_engine(), expire_on_commit=False)
    return _session_factory


@contextmanager
def session_scope() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_schema() -> None:
    """Create the vector extension and all domain tables (idempotent)."""
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        # create_all is idempotent but never adds columns to existing tables;
        # keep the memory/checkpoint columns (记忆模块/断点恢复) usable on
        # databases created before they existed.
        conn.execute(
            text("ALTER TABLE cs_session_memory ADD COLUMN IF NOT EXISTS history JSONB DEFAULT '[]'")
        )
        conn.execute(
            text("ALTER TABLE cs_session_memory ADD COLUMN IF NOT EXISTS checkpoint JSONB DEFAULT '[]'")
        )
        conn.execute(
            text("ALTER TABLE cs_session_memory ADD COLUMN IF NOT EXISTS pending_refund JSONB DEFAULT '{}'")
        )
        conn.execute(
            text("ALTER TABLE cs_session_memory ADD COLUMN IF NOT EXISTS summary JSONB DEFAULT '{}'")
        )
        # P3 挂起诉求：客户悬而未决的二选一（如缺件：补发还是退款）。
        conn.execute(
            text("ALTER TABLE cs_session_memory ADD COLUMN IF NOT EXISTS pending_decision JSONB DEFAULT '{}'")
        )
        # 数据契约：已有库的物流事件补入库时间与外部事件幂等键。
        conn.execute(
            text("ALTER TABLE cs_logistics_events ADD COLUMN IF NOT EXISTS ingested_at TIMESTAMPTZ DEFAULT now()")
        )
        conn.execute(
            text("ALTER TABLE cs_logistics_events ADD COLUMN IF NOT EXISTS event_key VARCHAR(64) DEFAULT ''")
        )
        # P1-2 工单回写：已有库补 session_id / resolved_at 两列。
        conn.execute(
            text("ALTER TABLE cs_tickets ADD COLUMN IF NOT EXISTS session_id VARCHAR(64) DEFAULT ''")
        )
        conn.execute(
            text("ALTER TABLE cs_tickets ADD COLUMN IF NOT EXISTS resolved_at TIMESTAMPTZ")
        )
        conn.execute(
            text("ALTER TABLE cs_commitments ADD COLUMN IF NOT EXISTS conditional BOOLEAN DEFAULT FALSE")
        )
        # Bad Case 回流闭环：状态流转 / 来源 / 修复版本 / 结构化断言 / 回归结果 / 去重指纹。
        conn.execute(
            text("ALTER TABLE cs_bad_cases ADD COLUMN IF NOT EXISTS status VARCHAR(24) DEFAULT 'candidate'")
        )
        conn.execute(
            text("ALTER TABLE cs_bad_cases ADD COLUMN IF NOT EXISTS source VARCHAR(16) DEFAULT 'manual'")
        )
        conn.execute(
            text("ALTER TABLE cs_bad_cases ADD COLUMN IF NOT EXISTS fix_version VARCHAR(64) DEFAULT ''")
        )
        conn.execute(
            text("ALTER TABLE cs_bad_cases ADD COLUMN IF NOT EXISTS assertions JSONB DEFAULT '{}'")
        )
        conn.execute(
            text("ALTER TABLE cs_bad_cases ADD COLUMN IF NOT EXISTS regression JSONB DEFAULT '{}'")
        )
        conn.execute(
            text("ALTER TABLE cs_bad_cases ADD COLUMN IF NOT EXISTS fingerprint VARCHAR(64) DEFAULT ''")
        )
        conn.execute(
            text("ALTER TABLE cs_bad_cases ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ DEFAULT now()")
        )
        conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_cs_bad_cases_status ON cs_bad_cases (status)")
        )
        conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_cs_bad_cases_fingerprint ON cs_bad_cases (fingerprint)")
        )
    Base.metadata.create_all(engine)


def ping() -> bool:
    try:
        with get_engine().connect() as conn:
            conn.execute(text("select 1"))
        return True
    except Exception:
        return False
