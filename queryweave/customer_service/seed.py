"""Deterministic mock business data.

No real data is available, so the desk runs on a synthetic catalogue that is
shaped like a real one: orders span every lifecycle state and every policy
window (in-window, out-of-window, in-transit, unshipped, refunding, refunded),
so both tools and the golden set exercise the real branches.

Dates are relative to import time so the 7-day return window stays meaningful.
"""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, func, insert, select, text, update

from .db import init_schema, session_scope
from .embedding import embed, search_text
from .models import (
    AgentTrace,
    EvalRun,
    IdempotencyKey,
    KnowledgeChunk,
    LogisticsEvent,
    Order,
    Policy,
    Refund,
    Ticket,
)

NOW = datetime.now(UTC)

# (order_no, customer_id, name, phone, product, sku, qty, amount_cents, status,
#  days_since_order, shipped_after, delivered_after)
_ORDERS: list[tuple] = [
    ("WA10000001", "C1001", "张伟", "13800001111", "无线降噪耳机 Pro", "SKU-EAR-001", 1, 59900, "delivered", 3, 1, 2),
    ("WA10000002", "C1002", "李娜", "13800002222", "机械键盘 K8", "SKU-KEY-008", 1, 39900, "delivered", 12, 1, 4),
    ("WA10000003", "C1003", "王芳", "13800003333", "27 寸 4K 显示器", "SKU-MON-027", 1, 189900, "shipped", 2, 1, None),
    ("WA10000004", "C1004", "刘洋", "13800004444", "静音无线鼠标", "SKU-MOU-004", 2, 19900, "paid", 0, None, None),
    ("WA10000005", "C1005", "陈静", "13800005555", "无线降噪耳机 Pro", "SKU-EAR-001", 1, 59900, "refunding", 6, 1, 3),
    ("WA10000006", "C1006", "杨帆", "13800006666", "蓝牙音箱 Mini", "SKU-SPK-002", 1, 89900, "refunded", 20, 1, 4),
    ("WA10000007", "C1007", "赵敏", "13800007777", "便携显示器 15.6", "SKU-MON-015", 1, 129900, "delivered", 1, 0, 1),
    ("WA10000008", "C1008", "周杰", "13800008888", "轻薄笔记本 Air 14", "SKU-LAP-014", 1, 899900, "delivered", 5, 1, 3),
    ("WA10000009", "C1009", "吴磊", "13800009999", "USB-C 扩展坞", "SKU-DOC-009", 1, 29900, "delivered", 6, 1, 2),
    ("WA10000010", "C1010", "徐丽", "13800001010", "无线降噪耳机 Pro", "SKU-EAR-001", 2, 119800, "delivered", 9, 1, 4),
    ("WA10000011", "C1011", "孙鹏", "13800002111", "机械键盘 K8", "SKU-KEY-008", 1, 39900, "shipped", 4, 2, None),
    ("WA10000012", "C1012", "马超", "13800001212", "电竞鼠标 M3", "SKU-MOU-003", 1, 24900, "delivered", 2, 1, 1),
    ("WA10000013", "C1013", "朱琳", "13800001313", "27 寸 4K 显示器", "SKU-MON-027", 1, 189900, "delivered", 15, 1, 5),
    ("WA10000014", "C1014", "胡军", "13800001414", "蓝牙音箱 Mini", "SKU-SPK-002", 1, 89900, "paid", 1, None, None),
    ("WA10000015", "C1015", "郭敏", "13800001515", "USB-C 扩展坞", "SKU-DOC-009", 1, 29900, "delivered", 8, 1, 3),
    ("WA10000016", "C1016", "何伟", "13800001616", "便携显示器 15.6", "SKU-MON-015", 1, 129900, "refunded", 25, 1, 4),
    ("WA10000017", "C1017", "高静", "13800001717", "机械键盘 K8", "SKU-KEY-008", 1, 39900, "delivered", 4, 1, 2),
    ("WA10000018", "C1018", "林峰", "13800001818", "静音无线鼠标", "SKU-MOU-004", 1, 19900, "shipped", 3, 1, None),
    ("WA10000019", "C1019", "罗雨", "13800001919", "轻薄笔记本 Air 14", "SKU-LAP-014", 1, 899900, "refunding", 10, 1, 4),
    ("WA10000020", "C1020", "梁宇", "13800002020", "无线降噪耳机 Pro", "SKU-EAR-001", 1, 59900, "delivered", 0, 0, 0),
    ("WA10000021", "C1021", "宋佳", "13800002121", "27 寸 4K 显示器", "SKU-MON-027", 1, 189900, "closed", 40, 1, 5),
    ("WA10000022", "C1022", "唐磊", "13800002223", "蓝牙音箱 Mini", "SKU-SPK-002", 1, 89900, "delivered", 11, 1, 6),
    ("WA10000023", "C1023", "许诺", "13800002323", "电竞鼠标 M3", "SKU-MOU-003", 1, 24900, "delivered", 7, 1, 3),
    ("WA10000024", "C1024", "冯雷", "13800002424", "USB-C 扩展坞", "SKU-DOC-009", 1, 29900, "paid", 0, None, None),
]

_POLICIES: list[tuple[str, str, str, str]] = [
    (
        "P-REFUND-7D",
        "refund",
        "七天无理由退货政策",
        "自签收之日起 7 个自然日内，商品未使用、不影响二次销售的，支持七天无理由退货。"
        "退货需保持商品本体、配件、包装、赠品、发票完整。定制类、拆封的耗材、"
        "已激活的软件类商品不适用七天无理由。超过 7 天的不再受理无理由退货，"
        "但属于质量问题的按质量问题政策处理。",
    ),
    (
        "P-REFUND-TIMELINE",
        "refund",
        "退款到账时限",
        "退货商品寄回并质检通过后，退款将在 1-3 个工作日内发起。"
        "原路退回：微信/支付宝 1-3 个工作日到账，银行卡 3-7 个工作日到账。"
        "若超过 7 个工作日仍未到账，请提供订单号与支付流水，客服将升级为资金核查工单。",
    ),
    (
        "P-EXCHANGE-QUALITY",
        "quality",
        "质量问题换货与维修",
        "签收后 15 日内出现非人为质量问题的，可选择换货或退货退款，运费由商家承担。"
        "15 日至保修期内出现质量问题的，按保修政策提供维修或换新。"
        "需提供故障照片或视频，屏幕类商品需提供亮坏点特写。",
    ),
    (
        "P-SHIPPING-DELAY",
        "logistics",
        "物流延迟与丢件处理",
        "承诺 48 小时内发货。已发货但超过 72 小时无物流更新的，可发起物流催查。"
        "超过 7 天仍未送达的，可选补发或全额退款。确认丢件的，全额退款并补偿 10 元无门槛券。",
    ),
    (
        "P-ADDRESS-CHANGE",
        "order",
        "修改收货地址",
        "未发货订单可直接修改收货地址，每个订单限改一次。"
        "已发货订单无法修改地址，可联系承运商改派或申请拒收后重新下单。"
        "跨省改地址可能产生运费差额。",
    ),
    (
        "P-INVOICE",
        "invoice",
        "发票开具规则",
        "订单完成后 90 天内可申请电子普通发票，支持个人或企业抬头。"
        "增值税专用发票需提供一般纳税人资质，审核通过后 3 个工作日内开具。"
        "发票抬头一经开具不可修改，需红冲后重开。",
    ),
    (
        "P-RETURN-FREIGHT",
        "refund",
        "退货运费承担",
        "七天无理由退货的运费由买家承担，若订单含运费险可理赔。"
        "质量问题、发错货、少发漏发的退货运费由商家承担。"
        "退货运费以实际垫付凭证为准，最高不超过 25 元。",
    ),
    (
        "P-ESCALATION",
        "escalation",
        "升级工单与处理时限",
        "以下情形自动升级工单：单笔金额超过 5000 元、涉及资金核查、"
        "同一订单二次投诉、用户明确要求人工、涉及人身安全。"
        "工单受理后 2 小时内首次响应，24 小时内给出处理结论。",
    ),
]

_FAQ: list[tuple[str, str]] = [
    ("FAQ-ACCOUNT", "账号与订单关联", "下单账号与咨询账号不一致时，需提供下单手机号后四位与订单号完成核验。"),
    ("FAQ-COUPON", "优惠券与价保", "商品签收后 7 日内降价可申请价保，补差以优惠券形式发放，不折现。优惠券不叠加使用。"),
    ("FAQ-WARRANTY", "保修期限", "耳机、键鼠类保修 12 个月，显示器保修 36 个月，笔记本整机保修 24 个月，电池 12 个月。"),
]

# ---------- 扩充数据：更多客户/订单/政策，让检索与多轮对话有真实素材 ----------
# 与上面的手写 24 单共存：原始订单号不变，评测金标集不受影响。

_PRODUCTS: list[tuple[str, str, int]] = [
    ("无线降噪耳机 Pro", "SKU-EAR-001", 59900),
    ("机械键盘 K8", "SKU-KEY-008", 39900),
    ("27 寸 4K 显示器", "SKU-MON-027", 189900),
    ("静音无线鼠标", "SKU-MOU-004", 19900),
    ("电竞鼠标 M3", "SKU-MOU-003", 24900),
    ("蓝牙音箱 Mini", "SKU-SPK-002", 89900),
    ("便携显示器 15.6", "SKU-MON-015", 129900),
    ("轻薄笔记本 Air 14", "SKU-LAP-014", 899900),
    ("USB-C 扩展坞", "SKU-DOC-009", 29900),
    ("智能手表 S2", "SKU-WAT-002", 79900),
    ("电动牙刷 T5", "SKU-THB-005", 19900),
    ("空气净化器 P3", "SKU-PUR-003", 129900),
    ("破壁机 B7", "SKU-BLE-007", 49900),
    ("扫地机器人 X1", "SKU-VAC-001", 159900),
    ("颈椎按摩仪 M2", "SKU-MSG-002", 39900),
    ("智能台灯 L6", "SKU-LMP-006", 25900),
    ("降噪麦克风 M7", "SKU-MIC-007", 69900),
    ("移动固态硬盘 1T", "SKU-SSD-001", 79900),
    ("人体工学椅 Y3", "SKU-CHR-003", 189900),
    ("咖啡机 C2", "SKU-COF-002", 99900),
    ("儿童电话手表 K1", "SKU-WAT-001", 49900),
    ("4K 投影仪 P2", "SKU-PRJ-002", 329900),
    ("筋膜枪 F5", "SKU-MSG-005", 45900),
    ("空气炸锅 A4", "SKU-KIT-004", 39900),
    ("电子书阅读器 R2", "SKU-EBK-002", 99900),
    ("桌面麦克风支架 S1", "SKU-STD-001", 12900),
    ("路由器 AX6", "SKU-NET-006", 32900),
]

_SURNAMES = ["王", "李", "张", "刘", "陈", "杨", "赵", "黄", "周", "吴", "徐", "孙",
             "马", "朱", "胡", "郭", "何", "高", "林", "郑", "谢", "罗", "宋", "唐",
             "韩", "冯", "于", "董", "程", "曹", "袁", "邓", "许", "傅", "沈", "曾",
             "彭", "吕", "苏", "卢", "蒋", "蔡", "贾", "丁", "魏", "薛", "叶", "阎",
             "余", "潘", "杜", "戴", "夏", "钟", "汪", "田", "任", "姜", "范", "方"]

_GIVEN = ["一诺", "雨桐", "子轩", "梦琪", "浩然", "欣怡", "俊杰", "静怡", "志强", "雅婷",
          "嘉豪", "诗涵", "宇航", "若曦", "天佑", "晓彤", "博文", "思远", "佳琪", "明轩"]

# 每位客户 2-3 单，状态分布贴近真实售后构成：大量 delivered（跨退货窗口）、
# 少量在途/待发货，refunding / refunded / closed / paid 各占一定比例。
_STATUS_POOL = [
    "delivered", "delivered", "delivered", "delivered", "delivered", "delivered",
    "shipped", "shipped", "shipped", "paid", "paid", "refunding", "refunded", "closed",
]

# 生成的客户从 C2001 起、订单号从 WA10000101 起，与手写的 C1001-WA10000024 不相交。
_GENERATED_CUSTOMER_BASE = 2000
_GENERATED_ORDER_BASE = 100


def _generated_orders() -> list[tuple]:
    """Deterministic richer catalogue: 60 customers, 2-3 orders each."""
    rng = random.Random(20261109)
    rows: list[tuple] = []
    seq = _GENERATED_ORDER_BASE
    for index in range(200):
        customer_seq = _GENERATED_CUSTOMER_BASE + index + 1
        customer_id = f"C{customer_seq}"
        name = _SURNAMES[index % len(_SURNAMES)] + _GIVEN[(index * 7) % len(_GIVEN)]
        phone = f"139{rng.randint(10000000, 99999999)}"
        for _ in range(rng.choice((2, 2, 3, 4))):
            seq += 1
            product, sku, amount = _PRODUCTS[rng.randrange(len(_PRODUCTS))]
            status = _STATUS_POOL[rng.randrange(len(_STATUS_POOL))]
            days_ago = rng.randint(0, 45)
            shipped_after = None if status == "paid" else rng.randint(0, 2)
            delivered_after = None
            if status in {"delivered", "refunding", "refunded", "closed"}:
                delivered_after = shipped_after + rng.randint(1, 4)
            rows.append((
                f"WA1{seq:07d}", customer_id, name, phone, product, sku,
                rng.choice((1, 1, 1, 2)), amount, status, days_ago,
                shipped_after, delivered_after,
            ))
    return rows


_EXTRA_POLICIES: list[tuple[str, str, str, str]] = [
    ("P-REFUND-PARTIAL", "refund", "部分退款与赠品退回",
     "订单含赠品的，退货时需一并退回赠品；赠品未退回的，按赠品市场价从退款中扣除。"
     "套装商品支持单件退货，退款按单件实付金额计算，整单优惠按比例分摊。"
     "分期付款订单退款时，已出账分期正常扣款，未出账分期由平台关闭。"),
    ("P-REFUND-COUPON", "refund", "优惠券与退款金额",
     "使用优惠券的订单发生退货时，退款以实际支付金额为准。"
     "满减券订单整单退货的，券码在有效期内自动退回；部分退货的不退券。"
     "红包类优惠不退回。运费券退货后不补发。"),
    ("P-REFUND-PROGRESS", "refund", "退款进度查询",
     "退款发起后可在订单详情查看实时进度：待审核、已审核待退货、已收货待质检、质检通过待打款、已打款。"
     "质检通过后 24 小时内打款。若进度超过 7 个工作日无变化，可发起资金核查工单。"),
    ("P-EXCHANGE-PROCESS", "quality", "换货流程",
     "质量问题换货需先提交故障凭证，审核通过后商家寄出新机并安排上门取回旧机。"
     "换货商品与原商品同型号同规格，缺货时可协商更换其他型号并多退少补。"
     "换货商品的保修期重新计算。"),
    ("P-REPAIR-PROCESS", "quality", "维修服务流程",
     "保修期内维修免收检测费和维修费，往返运费由商家承担。"
     "保修期外维修先报价，确认后检测维修，往返运费由买家承担。"
     "维修周期一般为 7-15 个工作日，超期可申请备用机。"),
    ("P-INSPECT-RETURN", "refund", "退货质检标准",
     "退货商品需保持原有配件、包装、吊牌完整，外观无划痕、无使用痕迹。"
     "屏幕类商品需无亮坏点以外的物理损伤。查验不通过的将拒收退回，"
     "并在拒收凭证中列明原因，客户可申诉一次。"),
    ("P-FREIGHT-INSURANCE", "refund", "运费险理赔",
     "订单含运费险的，退货成功后系统自动理赔，保费赔付以保单额度为准，"
     "通常 72 小时内到账。理赔金额与实际退货运费差额部分由买家自理。"
     "运费险不保障换货往返运费。"),
    ("P-PRICE-PROTECT", "order", "价保细则",
     "自签收起 7 日内同一商品降价（不含秒杀、拼团、直播间专属价）可申请价保。"
     "价保补差以优惠券形式发放，有效期 30 天。已申请退货的订单不再受理价保。"),
    ("P-SHIPPING-TIMELINE", "logistics", "配送时效与范围",
     "现售商品 48 小时内发货，偏远地区 72 小时内发货。"
     "一线城市签收时效 1-3 天，二三线城市 2-5 天，偏远地区 5-8 天。"
     "大促期间时效顺延 1-2 天，页面会有醒目提示。"),
    ("P-PICKUP", "logistics", "上门取件",
     "退货支持上门取件，取件时效为预约后 2 小时内响应、当日取件。"
     "取件时快递员会当场验视商品外观，包装不完整可拒绝揽收。"
     "大件商品（显示器、笔记本除外）需自行包装或购买打包服务。"),
    ("P-RESEND", "quality", "漏发缺发错发处理",
     "客户反馈漏发、少发、缺发、错发的，属于商家发货行为责任：核实属实后 24 小时内安排补发或换发正确商品，补发运费由商家承担。"
     "核对依据是订单应发清单与包裹内实物、以及出库照片；缺件可整单补发或按缺件比例部分退款，由客户选择。"
     "错发商品客户可不退回并保留，正确商品补发；因错发产生的退货运费全部由商家承担。"
     "同订单二次发生漏发错发的，自动升级工单并优先人工跟进。"),
    ("P-PLATFORM-RESP", "platform", "平台与商家职责划分",
     "本平台客服负责平台交易链路事务：订单与物流查询、未发货取消与退款（资金由平台统一原路退回）、平台政策解释、物流催查与查件。"
     "缺件、漏发、少发、错发的补发与换货属于商家履约责任：平台客服核实并记录客户诉求后，引导客户联系商家客服处理，"
     "商家超过 48 小时未响应，客户可申请平台介入，平台客服核实后创建平台介入工单跟进。"
     "服务不满（如物流超时、客服体验问题）由平台按情况补偿：10 元以内无门槛券可由平台客服直接发放，超出额度需走审批，"
     "补偿发放后计入承诺台账，未兑现可催办。"),
    ("P-INSTALLMENT", "order", "分期付款与退款",
     "分期订单支持整单退货，退货后未出账分期自动结清，已出账部分按实际使用天数计息。"
     "分期订单不支持部分退货。退款优先冲抵分期本金。"),
    ("P-DEPOSIT", "order", "定金与尾款",
     "预售商品定金支付后不退，尾款支付前可申请退定金的场景仅限商家缺货或降价。"
     "尾款支付后按普通订单售后规则处理。定金膨胀金额不参与退款。"),
    ("P-CANCEL", "order", "订单取消规则",
     "未发货订单可随时自助取消，款项 1-3 个工作日原路退回。"
     "已打包待出库的订单需联系客服拦截，拦截成功后自动退款。"
     "已发货订单无法取消，可拒收后走退货流程。"),
    ("P-MEMBER", "faq", "会员权益",
     "金牌以上会员享退货免运费、专属客服通道、延长价保至 15 日等权益。"
     "会员权益不与运费险叠加，取高者适用。"),
    ("P-GIFT", "faq", "赠品与搭售",
     "赠品单独出库的，退货需一并退回。赠品已使用的按市场价折算扣除。"
     "搭售商品支持单独退货，主商品退货时搭售商品可一并退回。"),
    ("P-ACCOUNT-SEC", "faq", "账号安全",
     "涉及改地址、改手机号等敏感操作，需验证下单手机号或最近一笔订单信息。"
     "疑似盗号场景将先行冻结账户操作并转安全专员。"),
    ("P-BATCH", "faq", "批次与版本差异",
     "同型号商品不同批次的外观细节、配件版本可能存在差异，不属于质量问题。"
     "以商品详情页标示的版本为准，页面未标示的以最新批次为准。"),
]

_EXTRA_FAQ: list[tuple[str, str]] = [
    ("FAQ-DEVICE", "常见故障自查", "耳机无声先重置配对并检查充电触点；屏幕花屏先排除线缆与驱动；设备无法开机先连充 30 分钟。自查无效再申请售后。"),
    ("FAQ-ACCESSORY", "配件购买", "原装配件可在商城配件专区购买，保修期内非人为损坏的配件（充电器、数据线）可免费补发一次。"),
    ("FAQ-PACKAGING", "包装破损", "签收时发现外包装破损，可当场拒收或签收后 24 小时内拍照联系客服，按运输损坏处理，运费与损失由商家承担。"),
    ("FAQ-PROMO", "大促规则", "大促期间订单量激增，发货与退款审核时效顺延 1-2 天；价保以大促标价为基准，叠加券的实付价不参与价保。"),
    ("FAQ-CONTACT", "联系渠道", "在线客服 9:00-23:00，电话客服 24 小时。工单处理后结果会以短信和站内信通知，48 小时未响应可再次催单。"),
    ("FAQ-EVAL", "评价规则", "订单完成后 90 天内可评价。售后中的订单可暂缓评价，退款成功后评价自动隐藏退货相关内容。"),
    ("FAQ-ADDRESS", "地址与配送范围", "部分偏远地区不支持配送，下单时会提示。港澳台及海外地址需选择跨境通道，时效与运费另计。"),
    ("FAQ-TEST", "开箱验机", "笔记本、显示器支持开箱验机：外包装完好可现场开箱通电检查外观与屏幕，验机发现问题可当场拒收。"),
]


def _at(days_ago: int, hour: int = 10) -> datetime:
    base = NOW - timedelta(days=days_ago)
    return base.replace(hour=hour, minute=0, second=0, microsecond=0)


def _chunks(doc_id: str, category: str, content: str, size: int = 60) -> list[tuple[str, str, str, int, str]]:
    """Split a policy into overlapping-ish sentence chunks."""
    sentences = [part.strip() for part in content.replace("\n", "").split("。") if part.strip()]
    chunk, chunks = "", []
    for sentence in sentences:
        candidate = f"{chunk}{sentence}。" if chunk else f"{sentence}。"
        if len(candidate) > size and chunk:
            chunks.append((doc_id, category, chunk, len(chunks), chunk))
            chunk = f"{sentence}。"
        else:
            chunk = candidate
    if chunk:
        chunks.append((doc_id, category, chunk, len(chunks), chunk))
    return chunks


def ensure_docs() -> int:
    """幂等补种政策文档：库中缺失的 (doc_id, chunk) 才插入。

    新增政策（如漏发缺发错发处理）不要求整库重置——seed(force=True) 会
    清掉退款/工单等业务数据，这里只补文档，不出别的手。
    """
    init_schema()
    added = 0
    with session_scope() as session:
        existing = set(session.scalars(select(Policy.doc_id)).all())
        wanted: list[tuple[str, str, str, str, str]] = [
            (doc_id, category, title, content, "政策库")
            for doc_id, category, title, content in [*_POLICIES, *_EXTRA_POLICIES]
        ] + [
            (doc_id, "faq", title, content, "FAQ")
            for doc_id, title, content in [*_FAQ, *_EXTRA_FAQ]
        ]
        for doc_id, category, title, content, source in wanted:
            if doc_id in existing:
                continue
            session.add(Policy(doc_id=doc_id, category=category, title=title,
                               content=content, effective_from=_at(365), source=source))
            for cid, cat, chunk, index, _raw in _chunks(doc_id, category, content):
                session.add(KnowledgeChunk(
                    doc_id=cid, chunk_index=index, content=chunk, category=cat,
                    embedding=embed(f"{title}。{chunk}"),
                    tsv=text("to_tsvector('simple', :t)").bindparams(
                        t=search_text(f"{title}。{chunk}"),
                    ),
                ))
            added += 1
    return added


def simulate_anomalies(order_no: str = "") -> dict:
    """故障注入：向物流事件表写入承运商侧的典型脏数据。

    覆盖重复事件、时钟回拨（未来事件）、乱序补推、延迟回传（occurred_at
    很早但 ingested_at 是现在）。所有行 event_key 以 SIM- 开头，便于
    cleanup_anomalies() 精确清理，不污染演示订单。
    """
    init_schema()
    from queryweave.customer_service.models import Order

    with session_scope() as session:
        order = (
            session.scalar(select(Order).where(Order.order_no == order_no.upper()))
            if order_no else
            session.scalar(select(Order).where(Order.status == "shipped"))
        )
        if order is None:
            return {"ok": False, "message": "找不到可用于注入的在途订单。"}
        target = order.order_no
        base = order.created_at if order.created_at.tzinfo else order.created_at.replace(tzinfo=UTC)
        now = datetime.now(UTC)
        samples = [
            (base + timedelta(days=1), now - timedelta(days=1), "SIM-DUP", "运输中", "重复事件 A"),
            (base + timedelta(days=1), now, "SIM-DUP2", "运输中", "重复事件 A"),
            (now + timedelta(days=3), now, "SIM-FUTURE", "已签收", "未来事件（时钟回拨）"),
            (base - timedelta(days=1), now, "SIM-LATE", "已揽收", "延迟回传的早期事件"),
        ]
        for occurred, ingested, key, status, description in samples:
            session.add(LogisticsEvent(
                order_no=target, occurred_at=occurred, ingested_at=ingested,
                event_key=key, status=status, location="仿真注入",
                description=description,
            ))
    return {"ok": True, "order_no": target, "injected": len(samples),
            "cases": ["duplicate", "future", "out_of_order_late_backfill"]}


def cleanup_anomalies() -> int:
    """清理仿真注入的物流事件，恢复演示库。"""
    init_schema()
    with session_scope() as session:
        result = session.execute(
            delete(LogisticsEvent).where(LogisticsEvent.event_key.like("SIM-%"))
        )
        return result.rowcount


# 与 _ORDERS 保持一致，供旧库的幂等修复直接对齐新样例数据。
_PREFERRED_PHONES = {"C1011": "13800002111", "C1022": "13800002223"}


def repair_demo_phones() -> dict:
    """给共用手机号的客户分配唯一号码（幂等），保证每个演示账号可独立登录。

    旧样例里 13800001111 / 13800002222 各被两个 customer_id 共用，登录解析会
    落到不同客户。保留 customer_id 最小的那组不变，其余优先对齐 _ORDERS 的
    新号码，冲突时从 1380009xxxx 段分配；已修好的库重复执行不会再改动。
    """
    init_schema()
    with session_scope() as session:
        rows = session.execute(
            select(Order.customer_phone, Order.customer_id)
            .where(Order.customer_phone.isnot(None), Order.customer_phone != "")
            .group_by(Order.customer_phone, Order.customer_id)
        ).all()
        used = {row[0] for row in session.execute(select(Order.customer_phone).distinct()).all()}
        groups: dict[str, list[str]] = {}
        for phone, customer_id in rows:
            groups.setdefault(phone, []).append(customer_id)
        next_no = 13800090000
        changed: dict[str, str] = {}
        for customer_ids in groups.values():
            for customer_id in sorted(customer_ids)[1:]:
                preferred = _PREFERRED_PHONES.get(customer_id, "")
                if preferred and preferred not in used:
                    new_phone = preferred
                else:
                    while str(next_no) in used:
                        next_no += 1
                    new_phone = str(next_no)
                    next_no += 1
                used.add(new_phone)
                changed[customer_id] = new_phone
        for customer_id, new_phone in changed.items():
            session.execute(
                update(Order).where(Order.customer_id == customer_id)
                .values(customer_phone=new_phone)
            )
    return {"changed": changed, "count": len(changed)}


def seed(force: bool = False) -> dict[str, int]:
    init_schema()
    # ingest 导入的业务文档（DOC-）由人工维护，seed 无权删除：
    # 评测每次 seed(force=True) 重置演示数据，不能把国补等知识一并清掉。
    preserved: list[tuple[object, dict]] = []
    with session_scope() as session:
        existing = session.scalar(select(func.count()).select_from(Order)) or 0
        if existing and not force:
            return {"orders": existing, "skipped": 1}

        if force:
            for model in (Policy, KnowledgeChunk):
                rows = session.scalars(
                    select(model).where(model.doc_id.like("DOC-%"))
                ).all()
                preserved.extend(
                    (model, {c.name: getattr(row, c.name) for c in model.__table__.columns})
                    for row in rows
                )
            # Business tables only: audit traces and eval runs are the record of
            # what happened and must survive a data reset.
            for model in (LogisticsEvent, Refund, Ticket, KnowledgeChunk, Policy, Order,
                          IdempotencyKey):
                session.execute(delete(model))

        for row in [*_ORDERS, *_generated_orders()]:
            (order_no, customer_id, name, phone, product, sku, qty, amount, status,
             days_ago, shipped_after, delivered_after) = row
            created = _at(days_ago)
            session.add(Order(
                order_no=order_no,
                customer_id=customer_id,
                customer_name=name,
                customer_phone=phone,
                product_name=product,
                sku=sku,
                quantity=qty,
                amount_cents=amount,
                status=status,
                channel="web",
                address=f"{name} 收，上海市浦东新区世纪大道 {100 + days_ago} 号",
                created_at=created,
                paid_at=created + timedelta(minutes=3) if status != "pending" else None,
                shipped_at=created + timedelta(days=shipped_after) if shipped_after is not None else None,
                delivered_at=(created + timedelta(days=delivered_after)
                              if delivered_after is not None else None),
            ))

            events: list[tuple[int, str, str, str]] = [
                (0, "已揽收", "上海分拨中心", "商家已发货，快件已揽收"),
            ]
            if shipped_after is not None:
                events.append((shipped_after, "运输中", "上海转运中心", "快件已发往目的地"))
            if delivered_after is not None:
                events.append((delivered_after, "派送中", "目的地营业点", "快件正在派送"))
                events.append((delivered_after, "已签收", "收货地址", "快件已由本人签收"))
            elif shipped_after is not None:
                events.append((shipped_after + 1, "运输中", "途中", "快件在途，暂无更新"))
            for offset, status_text, location, description in events:
                session.add(LogisticsEvent(
                    order_no=order_no,
                    occurred_at=created + timedelta(days=offset),
                    status=status_text,
                    location=location,
                    description=description,
                ))

            # 让"退款中/已退款"状态有对应的退款单可查（幂等键防重复）。
            if status in {"refunding", "refunded"}:
                refund_no = f"RF2026{order_no[-8:]}"
                refund_status = "accepted" if status == "refunding" else "completed"
                refund_payload = {
                    "ok": True, "replayed": True, "refund_no": refund_no,
                    "order_no": order_no, "amount_cents": amount,
                    "amount_yuan": round(amount / 100, 2), "status": refund_status,
                }
                session.add(Refund(
                    refund_no=refund_no, order_no=order_no, amount_cents=amount,
                    reason="no_reason", status=refund_status,
                    idempotency_key=f"refund:seed:{order_no}",
                    created_at=created + timedelta(days=(delivered_after or 0) + 1, hours=3),
                ))
                session.add(IdempotencyKey(
                    key=f"refund:seed:{order_no}", scope="refund", result=refund_payload,
                ))
            # 更丰富的售后任务：物流催查、价保、发票、投诉等未结工单。
            tail = int(order_no[-4:])
            ticket_case = ""
            if status == "shipped" and days_ago >= 4:
                ticket_case = ("logistics", "运输中长时间无更新，客户催查", "open")
            elif status == "delivered" and tail % 11 == 0:
                ticket_case = ("invoice", "申请开具增值税专用发票", "open")
            elif status == "delivered" and tail % 13 == 0:
                ticket_case = ("price", "签收后降价，申请价保补差", "open")
            elif status == "refunding":
                ticket_case = ("complaint", "退款进度咨询，二次进线", "open")
            elif status in {"refunded", "closed"}:
                ticket_case = ("refund", f"{product} 退货退款，已办结", "closed")
            if ticket_case:
                category, summary, ticket_status = ticket_case
                session.add(Ticket(
                    ticket_no=f"TK2026{order_no[-8:]}",
                    order_no=order_no, category=category,
                    summary=summary,
                    priority="high" if category == "complaint" else "normal",
                    status=ticket_status,
                    idempotency_key=f"ticket:seed:{order_no}",
                    created_at=created + timedelta(days=(delivered_after or 0) + 2, hours=5),
                ))

        for doc_id, category, title, content in [*_POLICIES, *_EXTRA_POLICIES]:
            session.add(Policy(doc_id=doc_id, category=category, title=title, content=content,
                               effective_from=_at(365), source="政策库"))
            for cid, cat, chunk, index, _raw in _chunks(doc_id, category, content):
                session.add(KnowledgeChunk(
                    doc_id=cid, chunk_index=index, content=chunk, category=cat,
                    embedding=embed(f"{title}。{chunk}"),
                    tsv=text("to_tsvector('simple', :t)").bindparams(
                        t=search_text(f"{title}。{chunk}"),
                    ),
                ))

        for doc_id, title, content in [*_FAQ, *_EXTRA_FAQ]:
            session.add(Policy(doc_id=doc_id, category="faq", title=title, content=content,
                               effective_from=_at(365), source="FAQ"))
            for cid, cat, chunk, index, _raw in _chunks(doc_id, "faq", content):
                session.add(KnowledgeChunk(
                    doc_id=cid, chunk_index=index, content=chunk, category=cat,
                    embedding=embed(f"{title}。{chunk}"),
                    tsv=text("to_tsvector('simple', :t)").bindparams(
                        t=search_text(f"{title}。{chunk}"),
                    ),
                ))

        for model, values in preserved:
            session.execute(insert(model).values(**values))

    with session_scope() as session:
        return {
            "orders": session.scalar(select(func.count()).select_from(Order)) or 0,
            "logistics": session.scalar(select(func.count()).select_from(LogisticsEvent)) or 0,
            "policies": session.scalar(select(func.count()).select_from(Policy)) or 0,
            "chunks": session.scalar(select(func.count()).select_from(KnowledgeChunk)) or 0,
        }


if __name__ == "__main__":
    import json

    print(json.dumps(seed(force="--force" in __import__("sys").argv), ensure_ascii=False))
