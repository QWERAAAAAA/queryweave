"""Refund / return decision rules.

This is the deterministic half of the agent: the model may explain, but the
verdict comes from here. Every branch returns the policy document ids it relied
on, so the audit record can prove *why* a request was accepted or refused.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

from . import playbook

# 退货窗口、质量受理期与审批金额不再写死在代码里，统一读版本化 playbook；
# 下面的 P-* 是知识库文档 ID，只作为审计引用，不是业务规则。
RETURN_POLICY = "P-REFUND-7D"
QUALITY_POLICY = "P-EXCHANGE-QUALITY"
TIMELINE_POLICY = "P-REFUND-TIMELINE"
FREIGHT_POLICY = "P-RETURN-FREIGHT"
ESCALATION_POLICY = "P-ESCALATION"
ADDRESS_POLICY = "P-ADDRESS-CHANGE"


@dataclass
class Decision:
    allowed: bool
    code: str
    message: str
    policy_ids: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    requires_escalation: bool = False
    days_since_delivery: int | None = None

    def as_dict(self) -> dict:
        return {
            "allowed": self.allowed,
            "code": self.code,
            "message": self.message,
            "policy_ids": list(self.policy_ids),
            "evidence": list(self.evidence),
            "requires_escalation": self.requires_escalation,
            "days_since_delivery": self.days_since_delivery,
        }


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def days_since_delivery(delivered_at: datetime | None, now: datetime | None = None) -> int | None:
    delivered = _aware(delivered_at)
    if delivered is None:
        return None
    current = now or datetime.now(UTC)
    return max(0, (current - delivered).days)


def evaluate_return(order, *, reason: str = "no_reason", now: datetime | None = None) -> Decision:
    """Decide whether a return/refund request is acceptable for ``order``."""
    reason = (reason or "no_reason").strip().lower()
    is_quality = reason in {"quality", "damaged", "defective", "质量问题", "损坏"}
    amount = int(getattr(order, "amount_cents", 0) or 0)
    status = str(getattr(order, "status", ""))
    order_no = str(getattr(order, "order_no", ""))
    rules = playbook.business_rules()
    return_days_limit = int(rules["return_window_days"])
    quality_days_limit = int(rules["quality_window_days"])
    escalate_amount = amount >= int(rules["approval_amount_cents"])

    evidence = [f"order={order_no}", f"status={status}", f"amount_cents={amount}", f"reason={reason}"]

    if status == "refunded":
        return Decision(False, "already_refunded", "该订单已完成退款，无需重复申请。",
                        [TIMELINE_POLICY], evidence)
    if status == "refunding":
        return Decision(True, "refund_in_progress", "退款已在处理中，审核通过后 1-3 个工作日原路退回。",
                        [TIMELINE_POLICY], evidence)
    if status in {"paid", "pending"}:
        # 待发货极速退款：货未出库，没有退货/质检/资金风险，不触发人工升级。
        return Decision(True, "unshipped_cancel", "订单尚未发货，可取消发货并极速全额退款。",
                        [TIMELINE_POLICY], evidence, requires_escalation=False)
    if status == "closed":
        return Decision(False, "order_closed", "订单已关闭，无法发起退货，如已支付请联系资金核查。",
                        [TIMELINE_POLICY], evidence, requires_escalation=True)

    days = days_since_delivery(getattr(order, "delivered_at", None), now)
    if days is None:
        return Decision(False, "not_delivered", "订单尚未签收，签收后可申请退货。",
                        [RETURN_POLICY], evidence, requires_escalation=escalate_amount)

    evidence.append(f"days_since_delivery={days}")

    if is_quality:
        if days <= quality_days_limit:
            return Decision(True, "quality_within_window",
                            f"签收第 {days} 天，属于质量问题受理期（{quality_days_limit} 日内），可换货或退货退款，运费由商家承担。",
                            [QUALITY_POLICY, FREIGHT_POLICY], evidence,
                            requires_escalation=escalate_amount)
        return Decision(False, "quality_out_of_window",
                        f"签收第 {days} 天，已超过 {quality_days_limit} 日质量问题受理期，可按保修政策申请维修或换新。",
                        [QUALITY_POLICY], evidence, requires_escalation=True)

    if days <= return_days_limit:
        return Decision(True, "no_reason_within_window",
                        f"签收第 {days} 天，在 {return_days_limit} 天无理由退货期内，商品不影响二次销售即可退货，退货运费由买家承担。",
                        [RETURN_POLICY, FREIGHT_POLICY], evidence,
                        requires_escalation=escalate_amount)

    return Decision(False, "out_of_window",
                    f"签收第 {days} 天，已超过 {return_days_limit} 天无理由退货期。若为质量问题请提供故障证明，按 {quality_days_limit} 日/保修政策处理。",
                    [RETURN_POLICY, QUALITY_POLICY], evidence,
                    requires_escalation=escalate_amount)


def evaluate_address_change(order, *, new_address: str = "", now: datetime | None = None) -> Decision:
    status = str(getattr(order, "status", ""))
    order_no = str(getattr(order, "order_no", ""))
    evidence = [f"order={order_no}", f"status={status}"]
    if not (new_address or "").strip():
        return Decision(False, "missing_address", "请提供新的收货地址（省市区 + 详细地址 + 收件人 + 电话）。",
                        [ADDRESS_POLICY], evidence)
    if status in {"paid", "pending"}:
        return Decision(True, "address_changeable", "订单未发货，可修改收货地址，每个订单限改一次。",
                        [ADDRESS_POLICY], evidence)
    if status in {"shipped", "delivered"}:
        return Decision(False, "already_shipped",
                        "订单已发货，无法直接修改地址，可联系承运商改派或拒收后重新下单。",
                        [ADDRESS_POLICY], evidence)
    return Decision(False, "address_not_changeable", "当前订单状态不支持修改地址。",
                    [ADDRESS_POLICY], evidence)
