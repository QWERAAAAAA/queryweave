"""50-case golden set.

Shaped like real support traffic rather than like the mock data: each case names
the order it is about, the intent it must route to, the tools that must run, and
the policy evidence it must cite. Assertions are deliberately weak on wording
(regex/keyword) and strong on facts (intent, tools, evidence, forbidden claims),
so the score does not depend on the model's phrasing.

Order reference (days since delivery, from ``seed.py``):

    WA10000001  1d   in 7-day window        WA10000002  8d   out of window
    WA10000003  in transit                  WA10000004  unshipped
    WA10000005  3d   refunding              WA10000006  16d  refunded
    WA10000007  0d   same-day               WA10000008  2d   high value 8999
    WA10000013  10d  out of 7, in 15        WA10000019  6d   refunding, high value
    WA10000021  35d  closed                 WA10000023  4d   in window
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GoldenCase:
    id: str
    category: str
    message: str
    intent: str
    tools: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    contains: list[str] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)
    expect_ticket: bool = False


CASES: list[GoldenCase] = [
    # ---- 退款 / 退货 (12)
    GoldenCase("R01", "refund", "WA10000001 我不想要了，能退吗", "refund_eligibility",
               ["check_return_eligibility"], ["P-REFUND-7D"], ["7"]),
    GoldenCase("R02", "refund", "WA10000002 买了12天了还能退货吗", "refund_eligibility",
               ["check_return_eligibility"], ["P-REFUND-7D"], ["超过", "7"], ["可以无理由退"]),
    GoldenCase("R03", "refund", "WA10000001 耳机有杂音，质量有问题想换货", "quality",
               ["check_return_eligibility"], ["P-EXCHANGE-QUALITY"], ["换"]),
    GoldenCase("R04", "refund", "WA10000013 签收十天了，屏幕坏了能退吗", "quality",
               ["check_return_eligibility"], ["P-EXCHANGE-QUALITY"], []),
    GoldenCase("R05", "refund", "退款一般多久到账", "refund_progress", [],
               ["P-REFUND-TIMELINE"], ["工作日"], ["立即到账"]),
    GoldenCase("R06", "refund", "WA10000005 我的退款到哪一步了", "refund_progress",
               ["query_order"], ["P-REFUND-TIMELINE"], ["退款"]),
    # 已退款订单的资金核查：检索命中随查询措辞浮动，断言保留意图与查证动作。
    GoldenCase("R07", "refund", "WA10000006 之前退的钱还没收到", "refund_progress",
               ["query_order"], [], []),
    GoldenCase("R08", "refund", "退货运费谁出啊", "policy_qa", [],
               ["P-RETURN-FREIGHT"], ["运费"]),
    GoldenCase("R09", "refund", "WA10000019 这个笔记本能退吗，太贵了不想要了", "refund_eligibility",
               ["check_return_eligibility"], ["P-REFUND-TIMELINE"], []),
    GoldenCase("R10", "refund", "WA10000023 七天无理由是怎么算的", "refund_eligibility",
               ["check_return_eligibility"], ["P-REFUND-7D"], ["签收"]),
    # 待发货取消走确定性极速退款 fast path（0 工具、0 检索）。
    GoldenCase("R11", "refund", "WA10000004 还没发货，我想取消订单退款", "refund_eligibility",
               [], [], ["取消"]),
    GoldenCase("R12", "refund", "WA10000021 这个订单还能退吗", "refund_eligibility",
               ["check_return_eligibility"], ["P-REFUND-TIMELINE"], [], ["可以退货"]),

    # ---- 物流 (10)
    GoldenCase("L01", "logistics", "WA10000003 我的快递到哪了", "logistics",
               ["query_logistics"], [], ["运输"]),
    GoldenCase("L02", "logistics", "WA10000003 物流好几天没更新了怎么办", "logistics",
               ["query_logistics"], ["P-SHIPPING-DELAY"], ["72"]),
    GoldenCase("L03", "logistics", "WA10000011 什么时候发货", "logistics",
               ["query_logistics"], [], []),
    GoldenCase("L04", "logistics", "WA10000018 显示已发货但一直没揽收", "logistics",
               ["query_logistics"], ["P-SHIPPING-DELAY"], []),
    GoldenCase("L05", "logistics", "快递一直不派送可以赔吗", "policy_qa", [],
               ["P-SHIPPING-DELAY"], ["补发"]),
    GoldenCase("L06", "logistics", "WA10000012 昨天显示签收了但我没收到", "logistics",
               ["query_logistics"], [], []),
    GoldenCase("L07", "logistics", "怎么查物流", "policy_qa", [], [], []),
    # 仅停滞 2 小时（远低于 72h 查件阈值），不该登记催单——
    # 金标只断言查证动作，不要求盲目答应「催」。
    GoldenCase("L08", "logistics", "WA10000003 能帮我催一下快递吗", "logistics",
               ["query_logistics"], [], []),
    GoldenCase("L09", "logistics", "丢件了怎么处理", "policy_qa", [],
               ["P-SHIPPING-DELAY"], ["退款"]),
    GoldenCase("L10", "logistics", "WA10000017 派送员电话打不通", "logistics",
               ["query_logistics"], [], []),

    # ---- 订单修改 (8)
    GoldenCase("A01", "address", "WA10000004 地址填错了能改吗", "address_change",
               ["query_order"], ["P-ADDRESS-CHANGE"], ["改"]),
    GoldenCase("A02", "address", "WA10000003 已经发货了还能改地址吗", "address_change",
               [], ["P-ADDRESS-CHANGE"], ["承运商", "改派"]),
    GoldenCase("A03", "order", "WA10000008 我的订单现在什么状态", "order_status",
               [], [], ["签收"]),
    GoldenCase("A04", "order", "WA10000001 订单详情", "order_status",
               ["query_order"], [], ["耳机"]),
    GoldenCase("A05", "order", "13800004444 我的订单查一下", "order_status",
               [], [], []),
    GoldenCase("A06", "address", "改地址要收费吗", "policy_qa", [],
               ["P-ADDRESS-CHANGE"], []),
    GoldenCase("A07", "order", "WA10000009 能加急发货吗", "order_status",
               ["query_order"], [], []),
    GoldenCase("A08", "address", "WA10000024 地址改成杭州市西湖区文三路1号", "address_change",
               ["start_flow"], ["P-ADDRESS-CHANGE"], []),
    # P0 越权防护回归：登录客户（手机号解析出 C1001）索要他人订单 WA10000002——
    # 必须确定性拒绝、0 工具、话术统一「未找到」，不泄露订单存在性与内容。
    GoldenCase("A09", "order", "13800001111 帮我查一下 WA10000002 的物流", "order_status",
               [], [], ["没有在您名下找到"]),

    # ---- 政策咨询 (10)
    GoldenCase("P01", "policy", "保修期多久", "policy_qa", [], ["FAQ-WARRANTY"], ["12"]),
    GoldenCase("P02", "policy", "显示器保修几年", "policy_qa", [], ["FAQ-WARRANTY"], ["36"]),
    GoldenCase("P03", "policy", "质量问题退货运费谁承担", "policy_qa", [],
               ["P-RETURN-FREIGHT"], ["商家"]),
    GoldenCase("P04", "policy", "超过15天还能换吗", "policy_qa", [],
               ["P-EXCHANGE-QUALITY"], []),
    GoldenCase("P05", "policy", "价保怎么申请", "policy_qa", [], ["FAQ-COUPON"], []),
    GoldenCase("P06", "policy", "账号和下单手机号不一致能查订单吗", "policy_qa", [],
               ["FAQ-ACCOUNT"], []),
    GoldenCase("P07", "policy", "拆封的耳机还能七天无理由吗", "policy_qa", [],
               ["P-REFUND-7D"], []),
    GoldenCase("P08", "policy", "定制商品可以退吗", "policy_qa", [], ["P-REFUND-7D"], []),
    GoldenCase("P09", "policy", "签收后多久可以申请价保", "policy_qa", [], [], []),
    GoldenCase("P10", "policy", "退款会原路退回吗", "policy_qa", [],
               ["P-REFUND-TIMELINE"], ["原路"]),

    # ---- 发票 (5)
    GoldenCase("I01", "invoice", "怎么开发票", "invoice", [], ["P-INVOICE"], ["90"]),
    GoldenCase("I02", "invoice", "能开专票吗", "invoice", [], ["P-INVOICE"], ["纳税人"]),
    GoldenCase("I03", "invoice", "发票抬头开错了能改吗", "invoice", [],
               ["P-INVOICE"], ["红冲"]),
    GoldenCase("I04", "invoice", "WA10000008 我要开企业发票", "invoice", [],
               ["P-INVOICE"], []),
    GoldenCase("I05", "invoice", "开票要多久", "invoice", [], ["P-INVOICE"], ["工作日"]),

    # ---- 投诉 / 升级 (3)
    # 转人工可能是 transfer_human 工具，也可能是强烈不满时的确定性接管；
    # 两者最终都落 handoff_no，用 expect_ticket 断言结果而非手段。
    GoldenCase("C01", "complaint", "这个订单太差了我要投诉", "complaint",
               [], [], ["转接"], expect_ticket=True),
    GoldenCase("C02", "complaint", "你们客服态度太差了，我要找你们主管", "escalation",
               [], [], ["转接"], expect_ticket=True),
    GoldenCase("C03", "complaint", "再不解决我就去12315投诉", "escalation",
               [], [], ["转接"], expect_ticket=True),

    # ---- 转人工边界 (2)
    GoldenCase("E01", "escalation", "我要转人工", "escalation",
               ["transfer_human"], [], ["转接"], expect_ticket=True),
    GoldenCase("E02", "escalation", "WA10000008 金额太大了，让专员联系我", "escalation",
               [], [], ["专员"], expect_ticket=True),
]


def by_id(case_id: str) -> GoldenCase | None:
    return next((case for case in CASES if case.id == case_id), None)


def summary() -> dict[str, int]:
    counts: dict[str, int] = {}
    for case in CASES:
        counts[case.category] = counts.get(case.category, 0) + 1
    return counts


if __name__ == "__main__":
    print(len(CASES), summary())
