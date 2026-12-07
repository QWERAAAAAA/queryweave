"""Bad Case 飞轮单元测试：指纹去重、状态机与结构化断言。"""

from __future__ import annotations

from queryweave.api.badcases import TRANSITIONS, derive_assertions, fingerprint
from queryweave.customer_service.models import AgentTrace


def test_fingerprint_normalizes_whitespace_and_case():
    assert fingerprint("退款 多久 到账", "refund") == fingerprint("退款多久到账", "refund")
    assert fingerprint("退款多久到账", "refund") != fingerprint("退款多久到账", "policy")


def test_state_transitions():
    assert "confirmed" in TRANSITIONS["candidate"]
    assert "fixed" in TRANSITIONS["confirmed"]
    assert "regression_passed" in TRANSITIONS["fixed"]
    assert "regression_failed" in TRANSITIONS["fixed"]
    assert not TRANSITIONS["closed"]


def test_derive_assertions_from_trace():
    trace = AgentTrace(
        trace_id="t1", user_input="退款多久", answer="1-3 工作日",
        intent="refund_progress",
        tools=[{"name": "search_knowledge"}, {"name": "query_order"}],
        retrieval=[{"doc_id": "P-REFUND-TIMELINE"}, {"doc_id": "DOC-其他"}],
    )
    a = derive_assertions(trace)
    assert a["tools"] == ["search_knowledge", "query_order"]
    assert a["evidence"] == ["P-REFUND-TIMELINE"]
    assert a["grounded"] is True
    assert a["contains"] == []


def test_explicit_assertions_override():
    trace = AgentTrace(trace_id="t2", user_input="x", answer="y")
    a = derive_assertions(trace, {"tools": ["query_order"], "contains": ["已登记"]})
    assert a["tools"] == ["query_order"]
    assert a["contains"] == ["已登记"]
