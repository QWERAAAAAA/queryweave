"""外部系统适配层：支付 / 承运商 / 券系统的显式端口 + mock 实现。

集成边界原则（可替换边界的落点）：

1. 业务代码只依赖 ``Protocol``，不认识任何具体供应商 SDK；
2. 每个外部动作都带幂等键，返回统一的 ``ExternalResult``（ok / external_ref / error）；
3. 生产接入 = 新增一个 Protocol 实现 + 配置切换，``fulfillment`` 与流程引擎零改动；
4. mock 实现支持故障注入，供重试 / 对账 / 降级演练使用。

故障注入环境变量：
    NANOBOT_CS_FULFILLMENT_FAIL=1        所有外部动作失败（沿用旧开关）
    NANOBOT_CS_ADAPTER_FAIL=refund,coupon 指定适配器失败（逗号分隔）
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ExternalResult:
    """所有适配器统一的返回契约。"""

    ok: bool
    external_ref: str = ""
    error: str = ""

    def as_dict(self) -> dict:
        return {"ok": self.ok, "external_ref": self.external_ref, "error": self.error}


@runtime_checkable
class PaymentAdapter(Protocol):
    """支付/退款系统：只负责资金动作，不判断业务是否该退。"""

    name: str

    def refund(self, *, order_no: str, amount_cents: int, idempotency_key: str) -> ExternalResult:
        ...


@runtime_checkable
class CarrierAdapter(Protocol):
    """承运商/OMS：补发单与查件单的外部受理。"""

    name: str

    def reship(self, *, order_no: str, idempotency_key: str) -> ExternalResult:
        ...

    def open_investigation(self, *, order_no: str, idempotency_key: str) -> ExternalResult:
        ...


@runtime_checkable
class CouponAdapter(Protocol):
    """券系统：发券。"""

    name: str

    def issue(self, *, order_no: str, amount_cents: int, idempotency_key: str) -> ExternalResult:
        ...


def _forced_fail(scope: str) -> bool:
    """scope 用履约类型（refund/resend/coupon）或适配器名（payment/carrier）都行。"""
    if os.environ.get("NANOBOT_CS_FULFILLMENT_FAIL") == "1":
        return True
    configured = {
        item.strip().lower()
        for item in os.environ.get("NANOBOT_CS_ADAPTER_FAIL", "").split(",")
        if item.strip()
    }
    alias = {"payment": "refund", "carrier": "resend"}
    return scope in configured or alias.get(scope, "") in configured


def _ref(prefix: str, idempotency_key: str) -> str:
    tail = (idempotency_key or "")[-12:].upper()
    return f"{prefix}-{tail}"


class MockPaymentAdapter:
    """支付网关 mock：成功返回 external_ref，故障注入返回超时。"""

    name = "mock-payment"

    def refund(self, *, order_no: str, amount_cents: int, idempotency_key: str) -> ExternalResult:
        if _forced_fail("payment"):
            return ExternalResult(False, error="payment_gateway_timeout")
        return ExternalResult(True, external_ref=_ref("PAY", idempotency_key))


class MockCarrierAdapter:
    """承运商 mock：补发受理与查件立案。"""

    name = "mock-carrier"

    def reship(self, *, order_no: str, idempotency_key: str) -> ExternalResult:
        if _forced_fail("carrier"):
            return ExternalResult(False, error="carrier_api_unavailable")
        return ExternalResult(True, external_ref=_ref("SHIP", idempotency_key))

    def open_investigation(self, *, order_no: str, idempotency_key: str) -> ExternalResult:
        if _forced_fail("carrier"):
            return ExternalResult(False, error="carrier_api_unavailable")
        return ExternalResult(True, external_ref=_ref("INV", idempotency_key))


class MockCouponAdapter:
    """券系统 mock。"""

    name = "mock-coupon"

    def issue(self, *, order_no: str, amount_cents: int, idempotency_key: str) -> ExternalResult:
        if _forced_fail("coupon"):
            return ExternalResult(False, error="coupon_service_rejected")
        return ExternalResult(True, external_ref=_ref("CPN", idempotency_key))


_ADAPTERS: dict[str, object] = {
    "refund": MockPaymentAdapter(),
    "resend": MockCarrierAdapter(),
    "coupon": MockCouponAdapter(),
}


def adapter_for(kind: str):
    """按履约类型取适配器；未知类型由调用方拒绝。"""
    return _ADAPTERS.get((kind or "").strip())


def registered_kinds() -> list[str]:
    return sorted(_ADAPTERS)


def submit_external(
    *,
    kind: str,
    order_no: str,
    idempotency_key: str,
    amount_cents: int = 0,
    force_fail: bool = False,
) -> ExternalResult:
    """统一的外部动作入口：业务层只调这里，不认识具体适配器。"""
    adapter = adapter_for(kind)
    if adapter is None:
        return ExternalResult(False, error=f"unknown_adapter:{kind}")
    if force_fail:
        return ExternalResult(False, error=f"{kind}_forced_failure")
    if kind == "refund":
        return adapter.refund(
            order_no=order_no, amount_cents=amount_cents, idempotency_key=idempotency_key,
        )
    if kind == "coupon":
        return adapter.issue(
            order_no=order_no, amount_cents=amount_cents, idempotency_key=idempotency_key,
        )
    return adapter.reship(order_no=order_no, idempotency_key=idempotency_key)
