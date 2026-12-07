"""QueryWeave 配置清单与读取助手。

各模块通过 ``os.environ`` 直接读取以获取最新值（便于测试动态覆盖），
本模块集中声明所有配置项、默认值与安全等级，作为唯一权威文档。
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Setting:
    name: str
    default: str
    description: str
    secret: bool = False


SETTINGS: tuple[Setting, ...] = (
    # 服务
    Setting("NANOBOT_CS_HOST", "127.0.0.1", "服务监听地址"),
    Setting("NANOBOT_CS_PORT", "8791", "服务端口"),
    Setting("NANOBOT_CS_LOG_LEVEL", "info", "uvicorn 日志级别"),
    # 存储与锁
    Setting("NANOBOT_CS_DSN", "postgresql+psycopg:///queryweave_biz", "业务库 DSN"),
    Setting("NANOBOT_CS_LOCAL_LOCK", "0", "设为 1 时退回进程内锁（仅调试）"),
    # 鉴权（生产必须覆盖）
    Setting("NANOBOT_CS_DEV_MODE", "1", "演示模式；生产必须为 0"),
    Setting("NANOBOT_CS_AUTH_SECRET", "nanobot-dev-secret", "令牌签名密钥", secret=True),
    Setting("NANOBOT_CS_ADMIN_TOKEN", "", "管理员令牌", secret=True),
    Setting("NANOBOT_CS_AUTH_COOLDOWN_SECONDS", "60", "验证码发送冷却"),
    Setting("NANOBOT_CS_AUTH_HOURLY_LIMIT", "20", "每小时验证码上限"),
    Setting("NANOBOT_CS_AUTH_MAX_FAILURES", "5", "验证码最大尝试次数"),
    Setting("NANOBOT_CS_AUTH_LOCK_SECONDS", "300", "失败锁定时间"),
    Setting("NANOBOT_CS_DEMO_LIMIT", "5", "演示账号数量上限"),
    # LLM
    Setting("NANOBOT_CONFIG_PATH", "~/.queryweave/config.json", "Provider 配置路径"),
    Setting("NANOBOT_CS_MODEL_OVERRIDE", "", "覆盖默认模型（model@provider）"),
    Setting("NANOBOT_CS_FALLBACK_MODEL", "", "备用模型（非流式重试）"),
    Setting("NANOBOT_CS_JUDGE_MODEL", "", "独立评审模型"),
    Setting("NANOBOT_CS_LLM_CACHE_DIR", "", "LLM 响应缓存目录"),
    Setting("NANOBOT_CS_LLM_RETRIES", "5", "LLM 重试次数"),
    Setting("NANOBOT_CS_LLM_MIN_INTERVAL", "0", "同 provider 请求最小间隔（秒）"),
    # 业务
    Setting("NANOBOT_CS_HOLIDAYS", "", "节假日列表（工作日计算）"),
    Setting("NANOBOT_CS_FULFILLMENT_FAIL", "0", "故障注入：履约失败"),
    Setting("NANOBOT_CS_ADAPTER_FAIL", "", "故障注入：外部适配器失败列表"),
)


def snapshot() -> dict[str, str]:
    """返回当前生效配置（密钥脱敏），供运维接口或排障使用。"""
    return {
        item.name: ("***" if item.secret and os.environ.get(item.name) else os.environ.get(item.name, item.default))
        for item in SETTINGS
    }
