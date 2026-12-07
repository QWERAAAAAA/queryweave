"""外部系统适配层契约测试。

这些测试约束的不是某个具体供应商，而是「可替换边界」本身：
每个适配器必须满足统一返回契约、幂等键透传、故障可注入；业务层只依赖
``submit_external``。替换真实支付/承运商/券系统时，这组测试必须继续通过。
"""

from __future__ import annotations

import pytest

from queryweave.customer_service import adapters
from queryweave.customer_service.adapters import (
    CarrierAdapter,
    CouponAdapter,
    ExternalResult,
    PaymentAdapter,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("NANOBOT_CS_FULFILLMENT_FAIL", raising=False)
    monkeypatch.delenv("NANOBOT_CS_ADAPTER_FAIL", raising=False)


def test_registry_covers_all_fulfillment_kinds():
    assert adapters.registered_kinds() == ["coupon", "refund", "resend"]


@pytest.mark.parametrize(
    ("kind", "protocol"),
    [("refund", PaymentAdapter), ("resend", CarrierAdapter), ("coupon", CouponAdapter)],
)
def test_adapter_implements_protocol(kind, protocol):
    adapter = adapters.adapter_for(kind)
    assert isinstance(adapter, protocol), f"{kind} 适配器不满足协议"


@pytest.mark.parametrize(
    ("kind", "prefix"),
    [("refund", "PAY-"), ("resend", "SHIP-"), ("coupon", "CPN-")],
)
def test_success_contract_returns_external_ref(kind, prefix):
    result = adapters.submit_external(
        kind=kind, order_no="WA10000001", idempotency_key="fulfil:test:0001",
        amount_cents=100,
    )
    assert isinstance(result, ExternalResult)
    assert result.ok is True
    assert result.external_ref.startswith(prefix)
    assert result.error == ""


def test_global_fault_injection_fails_every_adapter(monkeypatch):
    monkeypatch.setenv("NANOBOT_CS_FULFILLMENT_FAIL", "1")
    for kind in adapters.registered_kinds():
        result = adapters.submit_external(
            kind=kind, order_no="WA10000001", idempotency_key="k",
        )
        assert result.ok is False
        assert result.error


def test_per_adapter_fault_isolation(monkeypatch):
    monkeypatch.setenv("NANOBOT_CS_ADAPTER_FAIL", "refund")
    refund = adapters.submit_external(kind="refund", order_no="A", idempotency_key="k")
    coupon = adapters.submit_external(kind="coupon", order_no="A", idempotency_key="k")
    assert refund.ok is False and refund.error == "payment_gateway_timeout"
    assert coupon.ok is True


def test_force_fail_argument_wins_over_success_path():
    result = adapters.submit_external(
        kind="refund", order_no="A", idempotency_key="k", force_fail=True,
    )
    assert result.ok is False
    assert "forced_failure" in result.error


def test_unknown_kind_is_rejected_not_silently_succeeding():
    result = adapters.submit_external(kind="teleport", order_no="A", idempotency_key="k")
    assert result.ok is False
    assert result.error == "unknown_adapter:teleport"


def test_idempotency_key_is_passed_through_to_external_ref():
    first = adapters.submit_external(
        kind="coupon", order_no="A", idempotency_key="fulfill:coupon:WA1:case1",
    )
    second = adapters.submit_external(
        kind="coupon", order_no="A", idempotency_key="fulfill:coupon:WA1:case1",
    )
    assert first.external_ref == second.external_ref
