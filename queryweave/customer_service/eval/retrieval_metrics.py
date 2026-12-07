"""Retrieval quality: Recall@k and MRR@k over the knowledge base.

Two modes are reported because the desk rewrites the user's words before it
searches: ``raw`` measures the retriever alone (what a customer typed),
``expanded`` measures what the workflow actually sends. The gap between them is
the value of the per-intent query rewrite, and it is the honest way to report
the number — a retriever that only works on hand-written queries would be a
lie when the graph feeds it something else.

Runs fully offline (deterministic hashed embeddings + Postgres full-text).
"""

from __future__ import annotations

from dataclasses import dataclass

from queryweave.customer_service.retrieval import search


@dataclass(frozen=True)
class RetrievalCase:
    query: str  # what the customer typed
    expected: str  # doc_id that must be retrieved
    expansion: str = ""  # what the workflow searches with (empty → query)
    robust: bool = False  # 鲁棒性子集：错别字/口语化/间接表述/多意图


RETRIEVAL_CASES: tuple[RetrievalCase, ...] = (
    RetrievalCase("买了12天还能退吗", "P-REFUND-7D", "退货 政策 七天无理由 质量问题"),
    RetrievalCase("拆封了还能无理由退吗", "P-REFUND-7D", "退货 政策 七天无理由 质量问题"),
    RetrievalCase("定制的东西可以退吗", "P-REFUND-7D", "退货 政策 七天无理由 质量问题"),
    RetrievalCase("退款多久能到账", "P-REFUND-TIMELINE", "退款到账时限 审核 工作日"),
    RetrievalCase("退的钱什么时候退回来", "P-REFUND-TIMELINE", "退款到账时限 审核 工作日"),
    RetrievalCase("屏幕坏了能换吗", "P-EXCHANGE-QUALITY", "质量问题 换货 维修 运费"),
    RetrievalCase("过了15天还能保修吗", "P-EXCHANGE-QUALITY", "质量问题 换货 维修 运费"),
    RetrievalCase("快递一直不更新怎么办", "P-SHIPPING-DELAY", "物流延迟 超时 丢件 补发 处理"),
    RetrievalCase("丢件了怎么处理", "P-SHIPPING-DELAY", "物流延迟 超时 丢件 补发 处理"),
    RetrievalCase("一直不派送可以赔吗", "P-SHIPPING-DELAY", "物流延迟 超时 丢件 补发 处理"),
    RetrievalCase("已经发货了还能改地址吗", "P-ADDRESS-CHANGE", "修改收货地址 规则"),
    RetrievalCase("地址填错了要收费吗", "P-ADDRESS-CHANGE", "修改收货地址 规则"),
    RetrievalCase("怎么开发票", "P-INVOICE", "发票 开具 抬头 专票"),
    RetrievalCase("能开专票吗", "P-INVOICE", "发票 开具 抬头 专票"),
    RetrievalCase("发票抬头开错了", "P-INVOICE", "发票 开具 抬头 专票"),
    RetrievalCase("退货运费谁承担", "P-RETURN-FREIGHT", "退货运费 谁承担 质量问题"),
    RetrievalCase("无理由退货的运费谁出", "P-RETURN-FREIGHT", "退货运费 谁承担 质量问题"),
    RetrievalCase("我要投诉", "P-ESCALATION", "投诉 升级 工单 处理时限"),
    RetrievalCase("转人工处理要多久", "P-ESCALATION", "升级工单 处理时限"),
    # 漏发 / 缺发 / 错发（商家责任）处理路径
    RetrievalCase("少发了一个，怎么办", "P-RESEND", "漏发 缺发 错发 补发 换发 商家承担"),
    RetrievalCase("发错货了给我换", "P-RESEND", "漏发 缺发 错发 补发 换发 商家承担"),
    RetrievalCase("包裹里少了个东西", "P-RESEND", "漏发 缺发 错发 补发 换发 商家承担"),
    RetrievalCase("寄来的型号不对", "P-RESEND", "漏发 缺发 错发 补发 换发 商家承担"),
    RetrievalCase("漏发的运费谁出", "P-RETURN-FREIGHT", "退货运费 谁承担 质量问题"),
    RetrievalCase("保修期多久", "FAQ-WARRANTY", ""),
    RetrievalCase("显示器保修几年", "FAQ-WARRANTY", ""),
    RetrievalCase("价保怎么申请", "FAQ-COUPON", ""),
    RetrievalCase("签收后多久可以申请价保", "FAQ-COUPON", ""),
    RetrievalCase("账号和下单手机号不一致能查订单吗", "FAQ-ACCOUNT", ""),
    # ---------- 核心政策补充口语化变体 ----------
    RetrievalCase("下单七天了能退吗", "P-REFUND-7D", ""),
    RetrievalCase("商品不想要了可以退货吗", "P-REFUND-7D", ""),
    RetrievalCase("超过七天还能退吗", "P-REFUND-7D", ""),
    RetrievalCase("退款几天能到账", "P-REFUND-TIMELINE", ""),
    RetrievalCase("银行卡退款多久到", "P-REFUND-TIMELINE", ""),
    RetrievalCase("退款超过一周没到账怎么办", "P-REFUND-TIMELINE", ""),
    RetrievalCase("质量问题运费谁出", "P-EXCHANGE-QUALITY", ""),
    RetrievalCase("刚收货就坏了怎么处理", "P-EXCHANGE-QUALITY", "质量问题 换货 退货退款 15日 非人为 商家承担运费"),
    RetrievalCase("屏幕有坏点能换吗", "P-EXCHANGE-QUALITY", ""),
    RetrievalCase("物流好几天没动了", "P-SHIPPING-DELAY", ""),
    RetrievalCase("快递丢了怎么赔", "P-SHIPPING-DELAY", "物流延迟 丢件 确认丢件 全额退款 补偿无门槛券"),
    RetrievalCase("超过7天还没收到货怎么办", "P-SHIPPING-DELAY", ""),
    RetrievalCase("发货前能改地址吗", "P-ADDRESS-CHANGE", ""),
    RetrievalCase("订单地址写错了怎么改", "P-ADDRESS-CHANGE", ""),
    RetrievalCase("电子发票怎么申请", "P-INVOICE", ""),
    RetrievalCase("开专票需要什么资料", "P-INVOICE", ""),
    RetrievalCase("发票抬头错了能改吗", "P-INVOICE", ""),
    RetrievalCase("退货邮费自己出吗", "P-RETURN-FREIGHT", "退货运费 谁承担 买家承担 运费险 最高25元"),
    RetrievalCase("什么情况会转人工", "P-ESCALATION", ""),
    RetrievalCase("工单多久有结果", "P-ESCALATION", ""),
    # ---------- 部分退款与赠品 ----------
    RetrievalCase("退货时赠品要一起退回吗", "P-REFUND-PARTIAL", ""),
    RetrievalCase("赠品用过了退款会扣钱吗", "P-REFUND-PARTIAL", ""),
    RetrievalCase("套装可以只退一件吗", "P-REFUND-PARTIAL", ""),
    # ---------- 优惠券与退款金额 ----------
    RetrievalCase("用优惠券买的怎么退款", "P-REFUND-COUPON", ""),
    RetrievalCase("满减券退货后能退回吗", "P-REFUND-COUPON", ""),
    RetrievalCase("红包退款会给回来吗", "P-REFUND-COUPON", ""),
    # ---------- 退款进度 ----------
    RetrievalCase("退款到哪一步了怎么查", "P-REFUND-PROGRESS", "退款进度 订单详情 待审核 质检 打款 资金核查工单"),
    RetrievalCase("质检通过后多久打款", "P-REFUND-PROGRESS", ""),
    RetrievalCase("退款进度一直不动怎么办", "P-REFUND-PROGRESS", ""),
    # ---------- 换货流程 ----------
    RetrievalCase("换货的流程是什么", "P-EXCHANGE-PROCESS", ""),
    RetrievalCase("换货需要提供什么凭证", "P-EXCHANGE-PROCESS", ""),
    RetrievalCase("换的新机器保修怎么算", "P-EXCHANGE-PROCESS", "换货流程 保修期重新计算 同型号 多退少补"),
    # ---------- 维修流程 ----------
    RetrievalCase("维修一般要多久", "P-REPAIR-PROCESS", ""),
    RetrievalCase("保修期内维修要钱吗", "P-REPAIR-PROCESS", ""),
    RetrievalCase("过保了维修怎么收费", "P-REPAIR-PROCESS", ""),
    RetrievalCase("维修时间太长能给备用机吗", "P-REPAIR-PROCESS", ""),
    # ---------- 退货质检标准 ----------
    RetrievalCase("退货质检不合格怎么办", "P-INSPECT-RETURN", ""),
    RetrievalCase("吊牌剪了退货能过质检吗", "P-INSPECT-RETURN", ""),
    RetrievalCase("质检不通过会退回给我吗", "P-INSPECT-RETURN", ""),
    # ---------- 运费险 ----------
    RetrievalCase("运费险什么时候赔", "P-FREIGHT-INSURANCE", ""),
    RetrievalCase("运费险理赔多久到账", "P-FREIGHT-INSURANCE", ""),
    RetrievalCase("换货运费险赔吗", "P-FREIGHT-INSURANCE", ""),
    # ---------- 价保细则 ----------
    RetrievalCase("买完就降价了能补差价吗", "P-PRICE-PROTECT", ""),
    RetrievalCase("秒杀价降了可以价保吗", "P-PRICE-PROTECT", ""),
    RetrievalCase("申请退货了还能价保吗", "P-PRICE-PROTECT", ""),
    # ---------- 配送时效 ----------
    RetrievalCase("下单后什么时候发货", "P-SHIPPING-TIMELINE", ""),
    RetrievalCase("一般几天能送到", "P-SHIPPING-TIMELINE", "配送时效 签收时效 一线城市 偏远地区 发货48小时"),
    RetrievalCase("大促期间发货会慢吗", "P-SHIPPING-TIMELINE", ""),
    # ---------- 上门取件 ----------
    RetrievalCase("退货可以上门取件吗", "P-PICKUP", ""),
    RetrievalCase("快递员取件时会检查商品吗", "P-PICKUP", ""),
    RetrievalCase("大件退货要自己打包吗", "P-PICKUP", ""),
    # ---------- 平台与商家职责 ----------
    RetrievalCase("商家一直不处理怎么办", "P-PLATFORM-RESP", ""),
    RetrievalCase("平台介入怎么申请", "P-PLATFORM-RESP", ""),
    RetrievalCase("客服能直接发补偿券吗", "P-PLATFORM-RESP", ""),
    # ---------- 分期付款 ----------
    RetrievalCase("分期订单可以部分退货吗", "P-INSTALLMENT", ""),
    RetrievalCase("分期退货后没出账的怎么办", "P-INSTALLMENT", ""),
    # ---------- 定金尾款 ----------
    RetrievalCase("预售定金能退吗", "P-DEPOSIT", ""),
    RetrievalCase("不想要了定金给退吗", "P-DEPOSIT", ""),
    # ---------- 订单取消 ----------
    RetrievalCase("还没发货怎么取消订单", "P-CANCEL", ""),
    RetrievalCase("订单取消后多久退款", "P-CANCEL", ""),
    RetrievalCase("已经发货了还能取消吗", "P-CANCEL", ""),
    # ---------- 会员权益 ----------
    RetrievalCase("会员退货免运费吗", "P-MEMBER", ""),
    RetrievalCase("金牌会员有什么权益", "P-MEMBER", ""),
    RetrievalCase("会员价保可以延长吗", "P-MEMBER", ""),
    # ---------- 赠品搭售 ----------
    RetrievalCase("赠品是单独寄的需要退吗", "P-GIFT", ""),
    RetrievalCase("搭售的商品能单独退吗", "P-GIFT", ""),
    # ---------- 账号安全 ----------
    RetrievalCase("改手机号需要验证什么", "P-ACCOUNT-SEC", ""),
    RetrievalCase("怀疑账号被盗怎么办", "P-ACCOUNT-SEC", ""),
    # ---------- 批次差异 ----------
    RetrievalCase("和上次买的外观不一样是质量问题吗", "P-BATCH", ""),
    RetrievalCase("同型号配件版本不一样正常吗", "P-BATCH", ""),
    # ---------- 常见故障自查 ----------
    RetrievalCase("耳机没声音怎么办", "FAQ-DEVICE", ""),
    RetrievalCase("屏幕花屏了怎么排查", "FAQ-DEVICE", ""),
    RetrievalCase("设备开不了机怎么办", "FAQ-DEVICE", ""),
    # ---------- 配件 ----------
    RetrievalCase("充电器坏了能免费换吗", "FAQ-ACCESSORY", ""),
    RetrievalCase("数据线坏了怎么补发", "FAQ-ACCESSORY", ""),
    RetrievalCase("原装配件在哪里买", "FAQ-ACCESSORY", ""),
    # ---------- 包装破损 ----------
    RetrievalCase("收到包裹外箱破了怎么办", "FAQ-PACKAGING", "包装破损 拒收 24小时拍照 运输损坏 商家承担"),
    RetrievalCase("签收后发现盒子坏了怎么办", "FAQ-PACKAGING", ""),
    # ---------- 大促规则 ----------
    RetrievalCase("双十一发货会慢吗", "FAQ-PROMO", "大促 发货退款审核时效 顺延1-2天 价保基准"),
    RetrievalCase("大促期间退款要等多久", "FAQ-PROMO", ""),
    # ---------- 联系渠道 ----------
    RetrievalCase("人工客服几点上班", "FAQ-CONTACT", ""),
    RetrievalCase("工单结果怎么通知", "FAQ-CONTACT", ""),
    # ---------- 评价规则 ----------
    RetrievalCase("订单完成后多久可以评价", "FAQ-EVAL", ""),
    RetrievalCase("退货中的订单能评价吗", "FAQ-EVAL", ""),
    # ---------- 地址与配送范围 ----------
    RetrievalCase("能寄到香港吗", "FAQ-ADDRESS", "配送范围 偏远地区 港澳台 海外 跨境通道 时效运费"),
    RetrievalCase("偏远地区能下单吗", "FAQ-ADDRESS", ""),
    # ---------- 开箱验机 ----------
    RetrievalCase("可以开箱验机吗", "FAQ-TEST", ""),
    RetrievalCase("笔记本支持开机验货吗", "FAQ-TEST", ""),
    # ---------- 鲁棒性子集：错别字 / 口语化 / 间接表述 / 多意图 ----------
    # 这些查询不取自文档措辞，模拟真实用户的脏输入；改写环节负责归一化。
    RetrievalCase("退款好久能到帐啊", "P-REFUND-TIMELINE",
                  "退款到账时限 审核 工作日", robust=True),
    RetrievalCase("钱啥时候退回来呀", "P-REFUND-TIMELINE",
                  "退款到账时限 原路退回 工作日", robust=True),
    RetrievalCase("屏幕有怀点能换吗", "P-EXCHANGE-QUALITY",
                  "质量问题 换货 亮坏点 15日", robust=True),
    RetrievalCase("东西烂了想换个", "P-EXCHANGE-QUALITY",
                  "质量问题 换货 运费商家承担", robust=True),
    RetrievalCase("耳机没生音咋办", "FAQ-DEVICE",
                  "耳机无声 重置配对 自查", robust=True),
    RetrievalCase("退货时要不要邮费", "P-RETURN-FREIGHT",
                  "退货运费 买家承担 运费险 25元", robust=True),
    RetrievalCase("快递是不是弄丢了", "P-SHIPPING-DELAY",
                  "物流延迟 丢件 确认丢件 全额退款", robust=True),
    RetrievalCase("退钱太慢了等不及", "P-REFUND-PROGRESS",
                  "退款进度 打款 资金核查工单", robust=True),
    RetrievalCase("东西出了问题该找谁", "P-PLATFORM-RESP",
                  "平台职责 商家履责 记录诉求 引导联系商家", robust=True),
    RetrievalCase("不想修了想直接换个新的", "P-EXCHANGE-PROCESS",
                  "换货流程 同型号 多退少补", robust=True),
    RetrievalCase("我上礼拜买的东西昨天才到但是有质量问题想退货可以吗", "P-REFUND-7D",
                  "七天无理由 退货 质量问题", robust=True),
    RetrievalCase("退货的话运费和优惠券怎么算", "P-REFUND-COUPON",
                  "优惠券 退货 实付金额 券码退回", robust=True),
    RetrievalCase("想退货还要改收货地址怎么办", "P-ADDRESS-CHANGE",
                  "修改收货地址 未发货 限改一次", robust=True),
    RetrievalCase("分期买的东西坏了能退吗", "P-INSTALLMENT",
                  "分期订单 整单退货 结清", robust=True),
    RetrievalCase("订金给了现在不想要了", "P-DEPOSIT",
                  "定金 尾款 预售 不退", robust=True),
    RetrievalCase("还没发货的东西能退单么", "P-CANCEL",
                  "取消订单 未发货 原路退回", robust=True),
    RetrievalCase("会员退货是不是不收运费", "P-MEMBER",
                  "会员权益 退货免运费 金牌", robust=True),
    RetrievalCase("修个东西要等多少天", "P-REPAIR-PROCESS",
                  "维修周期 7-15个工作日 备用机", robust=True),
)


def _metrics(ranks: list[int], top_k: int = 5) -> dict:
    """单相关文档场景的全套指标。

    Recall@k = HitRate@k（期望文档出现在 top-k 的比例）；
    Precision@k = 命中数 / k；MRR@k = 命中排名倒数的均值（未命中记 0）；
    nDCG@k 用二值相关度：DCG = 1/log2(rank+1)，IDCG = 1。
    单相关文档下 MAP@k 与 MRR@k 数学等价，故不重复报告。
    """
    import math

    total = len(ranks)
    if not total:
        return {
            "cases": 0, "recall_at_k": 0.0, "precision_at_k": 0.0,
            "mrr_at_k": 0.0, "ndcg_at_k": 0.0,
        }
    hits_at_k = sum(1 for rank in ranks if rank)
    reciprocal = sum(1.0 / rank for rank in ranks if rank)
    dcg = sum(1.0 / math.log2(rank + 1) for rank in ranks if rank)
    return {
        "cases": total,
        "recall_at_k": round(hits_at_k / total, 4),
        "precision_at_k": round(hits_at_k / (total * top_k), 4),
        "mrr_at_k": round(reciprocal / total, 4),
        "ndcg_at_k": round(dcg / total, 4),
    }


def evaluate(*, top_k: int = 5, use_expansion: bool = False) -> dict:
    """Recall@k 与 MRR@k，含 standard / robust 子集拆分。

    standard：取自政策语义的常规查询；robust：错别字/口语化/间接表述/多意图
    的脏输入子集，模拟真实用户话术，不取自文档措辞。
    """
    ranks: list[int] = []
    robust_ranks: list[int] = []
    misses: list[dict] = []
    for case in RETRIEVAL_CASES:
        query = case.expansion if use_expansion and case.expansion else case.query
        hits = [hit.doc_id for hit in search(query, top_k=top_k).hits]
        rank = hits.index(case.expected) + 1 if case.expected in hits else 0
        (robust_ranks if case.robust else ranks).append(rank)
        if not rank:
            misses.append({"query": case.query, "searched": query,
                           "expected": case.expected, "got": hits})
    standard = _metrics(ranks, top_k)
    robust = _metrics(robust_ranks, top_k)
    overall = _metrics(ranks + robust_ranks, top_k)
    return {
        "top_k": top_k,
        "mode": "expanded" if use_expansion else "raw",
        "dedup": "doc",
        **overall,
        "standard": standard,
        "robust": robust,
        "misses": misses,
    }


if __name__ == "__main__":
    import json

    for k in (1, 3, 5):
        for mode in (False, True):
            report = evaluate(top_k=k, use_expansion=mode)
            brief = {key: value for key, value in report.items() if key != "misses"}
            print(json.dumps(brief, ensure_ascii=False))
            for miss in report["misses"]:
                print("  miss:", miss["query"], "->", miss["got"], "want", miss["expected"])
