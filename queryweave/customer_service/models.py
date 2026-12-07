"""Business-domain tables for the customer-service agent.

These tables live in Postgres (see ``db.py``) and are deliberately separate from
nanobot's own session store (SQLite). Cross-store linkage is by
``session_id`` / ``turn_id`` / ``trace_id`` only; there is no distributed
transaction.
"""

from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Local deterministic embeddings keep retrieval reproducible offline. Swapping
# in a hosted embedding model only requires changing ``embedding_dim``.
EMBEDDING_DIM = 512


class Base(DeclarativeBase):
    pass


class Order(Base):
    __tablename__ = "cs_orders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_no: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    customer_id: Mapped[str] = mapped_column(String(32), index=True)
    customer_name: Mapped[str] = mapped_column(String(64))
    customer_phone: Mapped[str] = mapped_column(String(32), default="")
    product_name: Mapped[str] = mapped_column(String(128))
    sku: Mapped[str] = mapped_column(String(32), index=True)
    quantity: Mapped[int] = mapped_column(Integer, default=1)
    amount_cents: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(24), index=True)
    channel: Mapped[str] = mapped_column(String(24), default="web")
    address: Mapped[str] = mapped_column(String(256), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    paid_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    shipped_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class LogisticsEvent(Base):
    __tablename__ = "cs_logistics_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_no: Mapped[str] = mapped_column(String(32), index=True)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # 事件时间（承运商侧）与入库时间分离：延迟回传/批量补推不能污染时效判定。
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    event_key: Mapped[str] = mapped_column(String(64), default="", index=True)
    status: Mapped[str] = mapped_column(String(32))
    location: Mapped[str] = mapped_column(String(128), default="")
    description: Mapped[str] = mapped_column(Text, default="")


class LogisticsInvestigation(Base):
    """查件状态机：疑似丢件 → 承运商确认 → 才允许补发/退款，防重复理赔。"""

    __tablename__ = "cs_logistics_investigations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    case_no: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    order_no: Mapped[str] = mapped_column(String(32), index=True)
    session_id: Mapped[str] = mapped_column(String(64), default="", index=True)
    carrier: Mapped[str] = mapped_column(String(64), default="")
    # awaiting_carrier / confirmed_lost / not_lost / resolved
    status: Mapped[str] = mapped_column(String(24), default="awaiting_carrier", index=True)
    resolution: Mapped[str] = mapped_column(String(24), default="")  # resend / refund
    note: Mapped[str] = mapped_column(Text, default="")
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    carrier_reply_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Fulfillment(Base):
    """履约单据：补发/退款/发券的外部动作，带状态、重试与对账。

    与 cs_refunds 分离：refunds 是业务结果，这里记录「对外部系统发起过什么、
    成功没有、对账平不平」，防止话术说了但系统没做。
    """

    __tablename__ = "cs_fulfillments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    fulfillment_no: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    order_no: Mapped[str] = mapped_column(String(32), index=True)
    kind: Mapped[str] = mapped_column(String(24), index=True)  # resend / refund / coupon
    # pending / submitted / succeeded / failed
    status: Mapped[str] = mapped_column(String(24), default="pending", index=True)
    amount_cents: Mapped[int] = mapped_column(Integer, default=0)
    external_ref: Mapped[str] = mapped_column(String(128), default="")
    case_no: Mapped[str] = mapped_column(String(32), default="", index=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    reconciled: Mapped[bool] = mapped_column(Boolean, default=False, index=True)


class SessionLease(Base):
    """跨进程会话租约：多实例部署时替代进程内 asyncio.Lock。"""

    __tablename__ = "cs_session_leases"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner: Mapped[str] = mapped_column(String(64))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Policy(Base):
    __tablename__ = "cs_policies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    category: Mapped[str] = mapped_column(String(32), index=True)
    title: Mapped[str] = mapped_column(String(200))
    content: Mapped[str] = mapped_column(Text)
    effective_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    source: Mapped[str] = mapped_column(String(128), default="")


class KnowledgeChunk(Base):
    __tablename__ = "cs_kb_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[str] = mapped_column(String(64), index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, default=0)
    content: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(32), index=True, default="")
    embedding = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    tsv = mapped_column(TSVECTOR, nullable=True)

    __table_args__ = (Index("ix_cs_kb_chunks_tsv", "tsv", postgresql_using="gin"),)


class Refund(Base):
    __tablename__ = "cs_refunds"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    refund_no: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    order_no: Mapped[str] = mapped_column(String(32), index=True)
    amount_cents: Mapped[int] = mapped_column(Integer, default=0)
    reason: Mapped[str] = mapped_column(String(128), default="")
    status: Mapped[str] = mapped_column(String(24), default="accepted", index=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Ticket(Base):
    __tablename__ = "cs_tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_no: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    order_no: Mapped[str] = mapped_column(String(32), index=True, default="")
    category: Mapped[str] = mapped_column(String(32), index=True)
    summary: Mapped[str] = mapped_column(Text)
    priority: Mapped[str] = mapped_column(String(16), default="normal")
    status: Mapped[str] = mapped_column(String(24), default="open", index=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    # P1-2 工单回写：记录建单会话，回写结果据此注入原会话唤醒对话。
    session_id: Mapped[str] = mapped_column(String(64), default="", index=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class TicketUpdate(Base):
    """P1-2 工单结果回写：专员侧处理完回写结果，下一轮注入原会话。"""

    __tablename__ = "cs_ticket_updates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_no: Mapped[str] = mapped_column(String(32), index=True)
    order_no: Mapped[str] = mapped_column(String(32), default="", index=True)
    status: Mapped[str] = mapped_column(String(24), default="resolved", index=True)
    note: Mapped[str] = mapped_column(Text, default="")
    # 注入对话后置位，保证每条回执只唤醒会话一次。
    injected: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Handoff(Base):
    """转人工单：体验型接管（takeover）与事务型转接（escalate）共用一张单。

    Agent 只负责「什么时候转、转什么」——转接包（摘要 / 已做操作 / 承诺台账 /
    客户信号 / 建议方案）让坐席不必让客户重讲；坐席 resolve 回写后，结果在
    下一轮注入原会话（injected 保证只回流唤醒一次）。不做坐席工作台。
    """

    __tablename__ = "cs_handoffs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    handoff_no: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    session_id: Mapped[str] = mapped_column(String(64), default="", index=True)
    customer_id: Mapped[str] = mapped_column(String(64), default="", index=True)
    order_no: Mapped[str] = mapped_column(String(32), default="", index=True)
    # takeover（体验型：不满 / 绕圈，主动接管）/ escalate（事务型：超权限退款、故障排查）
    mode: Mapped[str] = mapped_column(String(16), default="takeover", index=True)
    # open / resolved
    status: Mapped[str] = mapped_column(String(16), default="open", index=True)
    reason: Mapped[str] = mapped_column(Text, default="")
    summary: Mapped[str] = mapped_column(Text, default="")
    actions: Mapped[list] = mapped_column(JSONB, default=list)
    commitments: Mapped[list] = mapped_column(JSONB, default=list)
    signals: Mapped[dict] = mapped_column(JSONB, default=dict)
    suggestion: Mapped[str] = mapped_column(Text, default="")
    resolution: Mapped[str] = mapped_column(Text, default="")
    note: Mapped[str] = mapped_column(Text, default="")
    assignee: Mapped[str] = mapped_column(String(64), default="")
    # 结果回流注入一次
    injected: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Commitment(Base):
    """P1-1 承诺原文台账：客服每句承诺都落库，可催办、可追责、可评测。

    kind 取 refund_eta（退款到账）/ reply（响应时效）/ ship（发货）/
    resend（补发）/ other；status 取 open / fulfilled / expired。
    """

    __tablename__ = "cs_commitments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    commitment_no: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    order_no: Mapped[str] = mapped_column(String(32), default="", index=True)
    customer_id: Mapped[str] = mapped_column(String(32), default="", index=True)
    session_id: Mapped[str] = mapped_column(String(64), default="", index=True)
    kind: Mapped[str] = mapped_column(String(24), default="other", index=True)
    text: Mapped[str] = mapped_column(Text)
    deadline: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="open", index=True)
    # 条件性承诺（「确认丢件后才补偿」）不进催办，也不计入过期率。
    conditional: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class CustomerFact(Base):
    """P1-1 跨会话画像：带时间戳的事实条目（历史诉求、约定、偏好）。

    会话记忆随会话结束而失效；画像以 customer_id 为主键维度长期存在，
    每条都带 created_at，评测时按时间衰减。
    """

    __tablename__ = "cs_customer_facts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[str] = mapped_column(String(32), index=True)
    session_id: Mapped[str] = mapped_column(String(64), default="", index=True)
    kind: Mapped[str] = mapped_column(String(24), default="note", index=True)
    fact: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)


class BadCase(Base):
    """P1-2 bad case 回流：人工/评测标记的问题轮次，可转成回归金标。

    状态机：candidate（候选）→ confirmed（确认）→ fixed（已修复）
    → regression_passed / regression_failed（回归结果）；closed 为关闭。
    只有进入回归集的用例才参与防复发断言，避免未修复问题污染回归基线。
    """

    __tablename__ = "cs_bad_cases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(64), index=True)
    session_id: Mapped[str] = mapped_column(String(64), default="", index=True)
    user_input: Mapped[str] = mapped_column(Text, default="")
    answer: Mapped[str] = mapped_column(Text, default="")
    intent: Mapped[str] = mapped_column(String(48), default="")
    reason: Mapped[str] = mapped_column(String(200), default="")
    note: Mapped[str] = mapped_column(Text, default="")
    gold_converted: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    status: Mapped[str] = mapped_column(String(24), default="candidate", index=True)
    source: Mapped[str] = mapped_column(String(16), default="manual", index=True)
    fix_version: Mapped[str] = mapped_column(String(64), default="")
    assertions: Mapped[dict] = mapped_column(JSONB, default=dict)
    regression: Mapped[dict] = mapped_column(JSONB, default=dict)
    fingerprint: Mapped[str] = mapped_column(String(64), default="", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class IdempotencyKey(Base):
    __tablename__ = "cs_idempotency_keys"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    scope: Mapped[str] = mapped_column(String(32), index=True)
    result: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SessionMemory(Base):
    """What the desk remembers about a conversation between two turns.

    Support is a dialogue: the customer says "我的快递到哪了", the agent offers
    their orders, the customer answers "第一个". Persisting the identity plus the
    shortlist it offered is what makes that second turn possible — otherwise
    every turn starts blind and ends in "请提供订单号".
    """

    __tablename__ = "cs_session_memory"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    customer_id: Mapped[str] = mapped_column(String(32), default="")
    phone: Mapped[str] = mapped_column(String(32), default="")
    last_intent: Mapped[str] = mapped_column(String(48), default="")
    last_order_no: Mapped[str] = mapped_column(String(32), default="")
    candidates: Mapped[list] = mapped_column(JSONB, default=list)
    history: Mapped[list] = mapped_column(JSONB, default=list)
    checkpoint: Mapped[list] = mapped_column(JSONB, default=list)
    # 待确认退款：agent 已核验资格并报价，等用户（文字或点击）确认。
    pending_refund: Mapped[dict] = mapped_column(JSONB, default=dict)
    # 挂起诉求：客户提出但尚未定方案的二选一（缺件：补发还是退款）。
    pending_decision: Mapped[dict] = mapped_column(JSONB, default=dict)
    # 长对话压缩：超出逐字窗口的轮次折叠成结构化案件摘要。
    summary: Mapped[dict] = mapped_column(JSONB, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class AgentTrace(Base):
    """One row per user turn: the complete, replayable decision record."""

    __tablename__ = "cs_agent_trace"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    turn_id: Mapped[str] = mapped_column(String(64), index=True, default="")
    chat_id: Mapped[str] = mapped_column(String(64), index=True, default="")
    user_input: Mapped[str] = mapped_column(Text, default="")
    intent: Mapped[str] = mapped_column(String(48), index=True, default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    graph: Mapped[str] = mapped_column(String(48), default="")
    retrieval: Mapped[list] = mapped_column(JSONB, default=list)
    tools: Mapped[list] = mapped_column(JSONB, default=list)
    decision: Mapped[dict] = mapped_column(JSONB, default=dict)
    answer: Mapped[str] = mapped_column(Text, default="")
    grounded: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    latency: Mapped[dict] = mapped_column(JSONB, default=dict)
    cost: Mapped[dict] = mapped_column(JSONB, default=dict)
    recovery: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)


class AuthCode(Base):
    """登录验证码：只存 HMAC 摘要（16 位十六进制），不落明文。

    列为 String(16) 是历史结构；摘要截断到 64 bit，配合一次性消费与短 TTL
    （5 分钟）足够抵御库泄露后的撞码。
    """

    __tablename__ = "cs_auth_codes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    phone: Mapped[str] = mapped_column(String(32), index=True)
    code: Mapped[str] = mapped_column(String(16))
    consumed: Mapped[bool] = mapped_column(Boolean, default=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AuthThrottle(Base):
    """验证码撞码限流：按手机号记录失败次数与锁定窗口（跨进程一致）。"""

    __tablename__ = "cs_auth_throttle"

    phone: Mapped[str] = mapped_column(String(32), primary_key=True)
    failures: Mapped[int] = mapped_column(Integer, default=0)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AuthSession(Base):
    """登录会话令牌：绑定客户身份，所有客服请求以此为准。"""

    __tablename__ = "cs_auth_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    token: Mapped[str] = mapped_column(String(96), unique=True, index=True)
    phone: Mapped[str] = mapped_column(String(32), index=True)
    customer_id: Mapped[str] = mapped_column(String(64), index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class FlowRun(Base):
    """一次确定性流程（退款/改址/建工单）的可审计执行记录。"""

    __tablename__ = "cs_flow_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    kind: Mapped[str] = mapped_column(String(32), index=True)
    order_no: Mapped[str] = mapped_column(String(32), default="", index=True)
    status: Mapped[str] = mapped_column(String(24), default="running", index=True)
    current: Mapped[int] = mapped_column(Integer, default=0)
    steps: Mapped[list] = mapped_column(JSONB, default=list)
    payload: Mapped[dict] = mapped_column(JSONB, default=dict)
    decision: Mapped[dict] = mapped_column(JSONB, default=dict)
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    approver: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class EvalRun(Base):
    __tablename__ = "cs_eval_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    group_name: Mapped[str] = mapped_column(String(16), index=True)
    case_id: Mapped[str] = mapped_column(String(32), index=True)
    passed: Mapped[bool] = mapped_column(Boolean, default=False)
    score: Mapped[float] = mapped_column(Float, default=0.0)
    detail: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
