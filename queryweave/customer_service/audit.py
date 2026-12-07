"""Per-turn audit record.

One row per user turn, replayable: what the user said, how it was routed, which
evidence was retrieved, which tools ran with what digest, what was decided, how
long it took, what it cost, and whether the answer stayed inside the evidence.

This is the only "human interface" the system needs — there is no operator
console, so the trace must be enough to explain a turn after the fact.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from .db import session_scope
from .models import AgentTrace

# 知识库文档编号（P-REFUND-7D / FAQ-WARRANTY 等）。
_DOC_REF_RE = re.compile(r"\b(?:P|FAQ)-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")


def _digest(value: Any, limit: int = 240) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = text.replace("\n", " ").strip()
    return text if len(text) <= limit else f"{text[:limit]}…"


def _sha(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return "sha1:" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def new_trace_id() -> str:
    return f"tr_{datetime.now(UTC):%Y%m%d%H%M%S}{secrets.token_hex(3)}"


@dataclass
class TraceRecorder:
    session_id: str
    user_input: str
    chat_id: str = ""
    turn_id: str = ""
    trace_id: str = field(default_factory=new_trace_id)
    intent: str = ""
    confidence: float = 0.0
    graph: str = ""
    router_detail: dict = field(default_factory=dict)
    retrieval: list = field(default_factory=list)
    tools: list = field(default_factory=list)
    decision: dict = field(default_factory=dict)
    answer: str = ""
    grounded: bool = False
    latency: dict = field(default_factory=dict)
    cost: dict = field(default_factory=dict)
    recovery: dict = field(default_factory=dict)
    _started: float = field(default_factory=time.perf_counter)

    # ---- recording -------------------------------------------------------
    def set_route(self, route, graph: str) -> None:
        self.intent = route.intent
        self.confidence = float(route.confidence)
        self.graph = graph
        self.router_detail = route.as_dict()

    def add_retrieval(self, payload: dict) -> None:
        hits = payload.get("hits") or []
        self.retrieval.append({
            "query": payload.get("query", ""),
            "rrf_k": payload.get("rrf_k", 60),
            "candidates": payload.get("candidates", len(hits)),
            "hits": [
                {
                    "doc_id": hit.get("doc_id"),
                    "source": hit.get("source"),
                    "score": hit.get("score"),
                    "vector_rank": hit.get("vector_rank"),
                    "text_rank": hit.get("text_rank"),
                    "chunk": (hit.get("chunk") or "")[:160],
                }
                for hit in hits
            ],
        })

    def add_tool(
        self,
        name: str,
        args: Any,
        result: Any,
        *,
        latency_ms: int = 0,
        status: str = "ok",
        idempotency_key: str = "",
    ) -> None:
        # 工具结果里的政策编号（P-REFUND-7D 等）单独抽出：digest 只有 200 字符，
        # 深处的 policy_ids 会被截掉，评测证据与审计都需要完整引用。
        text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
        refs = sorted(set(_DOC_REF_RE.findall(text)))[:8]
        self.tools.append({
            "name": name,
            "args_digest": _digest(args),
            "args_hash": _sha(args),
            "result_digest": _digest(result, 200),
            "doc_refs": refs,
            "status": status,
            "latency_ms": latency_ms,
            "idempotency_key": idempotency_key,
        })

    def set_decision(self, **kwargs: Any) -> None:
        self.decision.update(kwargs)

    def finish(self, answer: str, *, grounded: bool, llm: Any = None) -> None:
        self.answer = answer
        self.grounded = grounded
        elapsed = int((time.perf_counter() - self._started) * 1000)
        self.latency = {"total_ms": elapsed}
        if llm is not None:
            self.latency["llm_ms"] = getattr(llm, "latency_ms", 0)
            self.cost = {
                "prompt_tokens": getattr(llm, "prompt_tokens", 0),
                "completion_tokens": getattr(llm, "completion_tokens", 0),
                "total_tokens": getattr(llm, "total_tokens", 0),
                "model": getattr(llm, "model", ""),
                "cny": round(getattr(llm, "total_tokens", 0) * 0.000002, 6),
            }

    # ---- persistence -----------------------------------------------------
    def save(self) -> str:
        with session_scope() as session:
            session.add(AgentTrace(
                trace_id=self.trace_id,
                session_id=self.session_id,
                turn_id=self.turn_id or self.trace_id,
                chat_id=self.chat_id,
                user_input=self.user_input[:4000],
                intent=self.intent,
                confidence=self.confidence,
                graph=self.graph,
                retrieval=self.retrieval,
                tools=self.tools,
                decision={**self.decision, "router": self.router_detail},
                answer=self.answer[:8000],
                grounded=self.grounded,
                latency=self.latency,
                cost=self.cost,
                recovery=self.recovery,
            ))
        return self.trace_id


def load_trace(trace_id: str) -> dict | None:
    with session_scope() as session:
        row = session.scalar(select(AgentTrace).where(AgentTrace.trace_id == trace_id))
        if row is None:
            return None
        return {
            "trace_id": row.trace_id,
            "session_id": row.session_id,
            "turn_id": row.turn_id,
            "chat_id": row.chat_id,
            "user_input": row.user_input,
            "intent": row.intent,
            "confidence": row.confidence,
            "graph": row.graph,
            "retrieval": row.retrieval,
            "tools": row.tools,
            "decision": row.decision,
            "answer": row.answer,
            "grounded": row.grounded,
            "latency": row.latency,
            "cost": row.cost,
            "recovery": row.recovery,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }


def list_traces(*, limit: int = 50, session_id: str = "", intent: str = "") -> list[dict]:
    statement = select(AgentTrace).order_by(AgentTrace.created_at.desc()).limit(max(1, min(limit, 200)))
    if session_id:
        statement = statement.where(AgentTrace.session_id == session_id)
    if intent:
        statement = statement.where(AgentTrace.intent == intent)
    with session_scope() as session:
        rows = session.scalars(statement).all()
        return [
            {
                "trace_id": row.trace_id,
                "session_id": row.session_id,
                "intent": row.intent,
                "confidence": row.confidence,
                "user_input": row.user_input[:120],
                "answer": row.answer[:160],
                "grounded": row.grounded,
                "latency_ms": (row.latency or {}).get("total_ms", 0),
                "tokens": (row.cost or {}).get("total_tokens", 0),
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in rows
        ]
