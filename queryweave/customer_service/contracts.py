"""生产数据契约层：把「外部系统不可信」这件事写进代码。

演示库里的物流轨迹是 seed 静态造的，上线后接的是承运商/OMS 推送：事件会
重复、乱序、延迟、批量补推，时间会回拨，轨迹也可能缺整段。本模块提供：

1. 业务时区（Asia/Shanghai）与工作日日历，取代散落各处的 UTC 差值；
2. ``normalize_events``：事件去重、未来事件丢弃、乱序检测、水位线、
   事件时间/入库时间分离、「订单已签收 > 轨迹」兜底；
3. ``fact``：给每条事实打来源（db/computed/policy）、证据、条件性、
   可否直接承诺的标记，供 grounded 校验与坐席视图使用；
4. ``guard_answer``：输出前置守卫，禁止把条件性补偿说成既成事实。

规则阈值全部来自版本化 playbook.business_rules()，环境变量可覆盖，不在
业务代码里写死 48/72/168。
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

BIZ_TZ = ZoneInfo("Asia/Shanghai")
UTC_TZ = UTC

# 简易节假日集合（生产应接日历服务；此处可配置覆盖）。
DEFAULT_HOLIDAYS: frozenset[str] = frozenset({"01-01", "05-01", "10-01", "10-02", "10-03"})


def now_utc() -> datetime:
    return datetime.now(UTC)


def now_biz() -> datetime:
    return datetime.now(BIZ_TZ)


def to_biz(value: datetime) -> datetime:
    """naive 视为 UTC（历史数据口径），再转业务时区。"""
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(BIZ_TZ)


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def biz_day_diff(later: datetime, earlier: datetime) -> int:
    """按业务时区的自然日差，避免 UTC 跨日导致的签收天数偏差。"""
    return (to_biz(later).date() - to_biz(earlier).date()).days


def add_business_days(start: datetime, days: int) -> datetime:
    """推进 N 个工作日（跳过周末与配置节假日），返回业务时区当日 23:59。"""
    holidays = set(
        part.strip()
        for part in os.environ.get("NANOBOT_CS_HOLIDAYS", "").split(",")
        if part.strip()
    ) or DEFAULT_HOLIDAYS
    cur = to_biz(start)
    moved = 0
    while moved < days:
        cur += timedelta(days=1)
        if cur.weekday() >= 5 or cur.strftime("%m-%d") in holidays:
            continue
        moved += 1
    return cur.replace(hour=23, minute=59, second=0, microsecond=0)


# ---------------- 规则：版本化配置 + 环境变量覆盖 ----------------

_RULE_KEYS = (
    "ship_promise_hours", "stuck_hours", "lost_hours", "future_tolerance_hours",
    "eta_days", "return_window_days", "quality_window_days", "approval_amount_cents",
)

_FALLBACK_RULES = {
    "ship_promise_hours": 48,
    "stuck_hours": 72,
    "lost_hours": 168,
    "future_tolerance_hours": 2,
    "eta_days": 3,
    "return_window_days": 7,
    "quality_window_days": 15,
    "approval_amount_cents": 500000,
}


def rules() -> dict:
    """唯一规则来源：playbook 版本化配置；运维可用环境变量临时覆盖。"""
    merged: dict = dict(_FALLBACK_RULES)
    try:
        from . import playbook

        merged.update(playbook.business_rules())
    except Exception:
        pass
    for key in _RULE_KEYS:
        env = os.environ.get(f"NANOBOT_CS_{key.upper()}")
        if env:
            try:
                merged[key] = int(env)
            except ValueError:
                continue
    return merged


def rule(name: str) -> int:
    return int(rules().get(name, _FALLBACK_RULES.get(name, 0)))


def sla_profile(*, address: str = "", now: datetime | None = None) -> dict:
    """按线路/大促窗口给 SLA 分层，避免一刀切阈值误判。

    remote（偏远线路）与大促窗口放宽停滞与丢件阈值，eta 同步顺延；
    承运商维度预留 ``carrier`` 参数由接入层传入。
    """
    current = to_biz(now or now_utc())
    remote_markers = ("新疆", "西藏", "内蒙", "青海", "甘肃", "宁夏", "海南")
    remote = any(marker in (address or "") for marker in remote_markers)
    promo = current.strftime("%m-%d") in {"11-11", "11-12", "11-13", "06-18", "06-19", "06-20"}
    scale = 1.5 if remote else (1.25 if promo else 1.0)
    base = rules()
    return {
        "profile": "remote" if remote else ("promo" if promo else "standard"),
        "scale": scale,
        "stuck_hours": int(base["stuck_hours"] * scale),
        "lost_hours": int(base["lost_hours"] * scale),
        "eta_days": int(base["eta_days"] * scale),
        "ship_promise_hours": int(base["ship_promise_hours"]),
        "source": "versioned_playbook+env+sla_profile",
    }


# ---------------- 外部事件契约 ----------------

@dataclass
class EventRecord:
    occurred_at: datetime          # 事件时间（承运商侧）
    ingested_at: datetime          # 入库/抓取时间
    status: str
    location: str
    description: str
    event_key: str

    def as_dict(self) -> dict:
        return {
            "occurred_at": self.occurred_at.isoformat(),
            "ingested_at": self.ingested_at.isoformat(),
            "status": self.status,
            "location": self.location,
            "description": self.description,
            "event_key": self.event_key,
        }


def _row_value(row, name: str, default=None):
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def normalize_events(rows, *, order_no: str, order_status: str = "",
                     delivered_at: datetime | None = None,
                     now: datetime | None = None) -> dict:
    """把外部事件流归一成可判定的事实，返回诊断信息而不是静默吞异常。"""
    current = _aware(now or now_utc())
    tolerance = timedelta(hours=rule("future_tolerance_hours"))
    seen: set[str] = set()
    duplicates = 0
    future = 0
    records: list[EventRecord] = []
    original_order: list[datetime] = []

    for row in rows:
        raw_occurred = _row_value(row, "occurred_at")
        if raw_occurred is None:
            continue
        occurred = _aware(raw_occurred if isinstance(raw_occurred, datetime)
                          else datetime.fromisoformat(str(raw_occurred)))
        ingested_raw = _row_value(row, "ingested_at")
        if ingested_raw is None and isinstance(row, dict):
            ingested_raw = row.get("created_at")
        ingested = _aware(ingested_raw) if isinstance(ingested_raw, datetime) else occurred
        status = str(_row_value(row, "status", "") or "")
        location = str(_row_value(row, "location", "") or "")
        description = str(_row_value(row, "description", "") or "")
        digest = hashlib.sha1(
            f"{order_no}|{occurred.isoformat()}|{status}|{description}".encode()
        ).hexdigest()[:20]
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        if occurred > current + tolerance:
            future += 1
            continue
        original_order.append(occurred)
        records.append(EventRecord(occurred, ingested, status, location, description, digest))

    records.sort(key=lambda item: item.occurred_at)
    out_of_order = sum(
        1 for before, after in zip(original_order, original_order[1:]) if after < before
    )
    watermark = records[-1].occurred_at if records else None
    stale_hours = (
        int((current - watermark).total_seconds() / 3600) if watermark is not None else None
    )
    terminal_override = None
    if order_status in {"delivered", "refunded", "refunding"} and delivered_at is not None:
        terminal_override = _aware(delivered_at)
        if watermark is None or terminal_override > watermark:
            # 订单已签收但轨迹缺失：以订单状态为准，不把「没回传」当「没送达」。
            watermark = terminal_override
            stale_hours = 0
    diagnostics = {
        "duplicate_events": duplicates,
        "future_events_dropped": future,
        "out_of_order_events": out_of_order,
        "watermark": watermark.isoformat() if watermark else "",
        "stale_hours": stale_hours,
        "terminal_override": terminal_override.isoformat() if terminal_override else "",
        "freshness_source": "event_time",
        "normalized_at": current.isoformat(),
        "timezone": "Asia/Shanghai",
    }
    latest = records[-1] if records else None
    return {
        "events": [item.as_dict() for item in records],
        "latest": latest.as_dict() if latest else None,
        "stale_hours": stale_hours,
        "diagnostics": diagnostics,
        "source": {
            "kind": "db+normalized",
            "table": "cs_logistics_events",
            "contract": "event_time/ingested_time/dedupe/watermark",
        },
    }


# ---------------- 事实标注与输出守卫 ----------------

def fact(value, *, source: str, evidence: str = "", conditional: bool = False,
         actionable: bool = True) -> dict:
    return {
        "value": value,
        "source": source,
        "evidence": evidence,
        "conditional": conditional,
        "actionable": actionable,
    }


# 「正在/已经发起退款」这类执行断言：没有履约单据时绝不能说出口。
_FLOW_CLAIM_RE = re.compile(
    r"(?:正在|已经|已|马上|立即)(?:为您|给您|帮您)?(?:发起|提交|办理|安排)"
    r".{0,6}(?:退款|补发|赔付|补偿|流程)"
    r"|预计.{0,12}(?:小时|工作日|天)内(?:完成|到账|处理)"
    r"|(?:退款|补发|补偿).{0,8}(?:流程已发起|已提交|已受理)"
    r"|(?:发起|提交|办理|安排)\s*(?:补发|退款|补偿|赔付)流程"
    r"|(?:已经|已|为您|帮您)(?:登记|记录)(?:跟进|介入|平台介入)?(?:记录|工单)"
)
# 条件性补偿：政策里带「确认/属实/核实后」才成立的承诺。
_COMPENSATION_RE = re.compile(
    r"(补偿|赔付|赠送|补一张|送您).{0,16}(券|元|红包|优惠券)"
    r"|\d+\s*元.{0,8}(?:补偿券|无门槛券|券)"
    r"|(?:已经|已|为您|给您)(?:补发|退款|发券|发放)"
)
_CONDITIONAL_RE = re.compile(r"若|如果|一经|一旦|确认|核实|属实|待|经承运商|之后|后再")
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？；\n])")
# 政策编号（P-REFUND-7D 等）：整句改写时要把句尾引用保留下来，
# 否则守卫会把自己刚删掉的「依据：P-XXX」变成 grounded 违规。
_DOC_REF_RE = re.compile(r"\b(?:P|FAQ)-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")
# 「已经为您退款」这类既成事实断言与「补偿一张券」这类条件承诺要分开处理。
_DONE_CLAIM_RE = re.compile(r"(?:已经|已|为您|给您)(?:补发|退款|发券|发放)")


def guard_answer(answer: str, *, backed: bool = False, executed: bool = False,
                 context: str = "") -> dict:
    """输出前置守卫：条件性补偿与执行断言都必须有单据背书。

    ``backed`` = 条件已成立（承运商确认丢件），允许说「可补偿」；
    ``executed`` = 本轮真的有退款单/工单/履约单，才允许说「已经/正在办理」。
    两者分开，避免「查件确认」被误当成「钱已经退了」。
    补偿改写采用短语级标记——模型常把补偿与选项编号写在同一句，整句替换会
    把「1. 全额退款…2. 补发…」弄成残缺答案。
    """
    text = answer or ""
    if not text:
        return {"ok": True, "answer": text, "violations": []}
    sentences = [part for part in _SENTENCE_SPLIT.split(text) if part.strip()]
    violations: list[str] = []
    rewritten: list[str] = []
    def _keep_cites(replacement: str, sentence: str) -> str:
        refs = sorted(set(_DOC_REF_RE.findall(sentence)))
        return f"{replacement}（依据：{'、'.join(refs)}）" if refs else replacement

    # 改写模板按意图上下文选择：物流语境说「登记查件」说得通，
    # 退款/订单语境照搬就会变成「已退款还要查件」的错话。
    done_templates = {
        "logistics": "这部分需要先经承运商确认并完成履约单据，我这边先帮您登记查件～",
    }
    done_default = "这部分需要先经系统核验并生成履约单据，才能实际办理～"
    # 订单状态列表（[WA… · 已退款](order:…)）是对既有状态的事实陈述，
    # 不是补偿承诺——改写它反而制造「已退款还要查件」的错话。
    status_list_re = re.compile(r"\]\(order:")

    for sentence in sentences:
        if not executed and _FLOW_CLAIM_RE.search(sentence):
            violations.append(sentence.strip()[:120])
            rewritten.append(_keep_cites(
                "这一步还没有实际办理，请点选下方选项，由系统生成履约单据后执行～",
                sentence,
            ))
        elif (not backed and _COMPENSATION_RE.search(sentence)
              and not _CONDITIONAL_RE.search(sentence)):
            if status_list_re.search(sentence):
                rewritten.append(sentence)
                continue
            violations.append(sentence.strip()[:120])
            if _DONE_CLAIM_RE.search(sentence):
                rewritten.append(_keep_cites(
                    done_templates.get(context, done_default),
                    sentence,
                ))
            else:
                rewritten.append(
                    _COMPENSATION_RE.sub(
                        lambda match: "（需承运商确认后）" + match.group(0), sentence,
                    )
                )
        else:
            rewritten.append(sentence)
    return {
        "ok": not violations,
        "answer": "".join(rewritten),
        "violations": violations,
        "context": context,
    }
