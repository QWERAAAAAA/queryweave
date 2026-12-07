"""Minimal OpenAI-compatible chat client.

Reads the provider the user already configured in ``~/.nanobot/config.json``
(``agents.defaults.provider`` → ``providers.<name>``), so the desk inherits the
existing credentials instead of introducing a second model config.

The full nanobot provider stack stays untouched and is used wherever an
``AgentRunner`` turn is required; this helper exists so the deterministic
workflow can make one bounded, cheap completion per turn and record exact token
usage for the cost metric.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

# 优先 QueryWeave 自有配置；未迁移时回退到既有 nanobot 配置，便于平滑升级。
_CONFIG_CANDIDATES = (
    os.environ.get("NANOBOT_CONFIG_PATH", ""),
    str(Path.home() / ".queryweave" / "config.json"),
    str(Path.home() / ".nanobot" / "config.json"),
)
CONFIG_PATH = next(
    (p for p in _CONFIG_CANDIDATES if p and Path(p).expanduser().exists()),
    str(Path.home() / ".queryweave" / "config.json"),
)


@dataclass
class LLMResult:
    text: str = ""
    model: str = ""
    provider: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    error: str = ""
    raw_usage: dict = field(default_factory=dict)
    # Native function-calling: the tool calls the model asked for, as OpenAI
    # returns them (``[{"id","type":"function","function":{"name","arguments"}}]``).
    tool_calls: list[dict] = field(default_factory=list)
    finish_reason: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict:
        return {
            "model": self.model,
            "provider": self.provider,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "tool_calls": self.tool_calls,
            "finish_reason": self.finish_reason,
        }


@dataclass
class ProviderSettings:
    provider: str
    model: str
    base_url: str
    api_key: str
    # Provider-level extraBody from config.json (e.g. OpenRouter reasoning),
    # merged into every request body without overriding desk-owned fields.
    extra_body: dict[str, Any] = field(default_factory=dict)


def _active_preset(defaults: dict, presets: dict) -> dict:
    """The preset the user activated in Settings → Models, if any.

    ``modelPreset`` is what "activate a model" writes; it does **not** rewrite
    ``agents.defaults.model``, so reading the raw defaults would silently keep
    using the previous model after a switch.
    """
    name = defaults.get("modelPreset") or defaults.get("model_preset")
    preset = presets.get(name) if name else None
    return preset if isinstance(preset, dict) else {}


def _resolve_provider(preset: dict, defaults: dict, providers: dict) -> str:
    for candidate in (preset.get("provider"), defaults.get("provider")):
        name = str(candidate or "")
        if name and name != "auto" and name in providers:
            return name
    # "auto" is resolved by nanobot's own router; the desk only needs a guess,
    # and a single configured provider is never a guess.
    configured = [
        name for name, value in providers.items()
        if isinstance(value, dict) and (value.get("apiKey") or value.get("api_key"))
    ]
    return configured[0] if len(configured) == 1 else (str(defaults.get("provider") or "openrouter"))


def provider_settings_by_name(name: str, model: str = "") -> ProviderSettings | None:
    """按供应商名取设置（跨供应商 judge 等场景用）；name 缺省 custom- 前缀自动补。"""
    path = CONFIG_PATH
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    providers = config.get("providers") or {}
    key = name if name in providers else f"custom-{name}"
    provider = providers.get(key) or {}
    if not provider:
        return None
    base_url = (
        provider.get("apiBase") or provider.get("api_base") or provider.get("baseUrl") or ""
    ).rstrip("/")
    api_key = provider.get("apiKey") or provider.get("api_key") or ""
    extra = provider.get("extraBody") or provider.get("extra_body") or {}
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except ValueError:
            extra = {}
    return ProviderSettings(
        provider=key,
        model=model or str(provider.get("model") or ""),
        base_url=base_url,
        api_key=str(api_key),
        extra_body=extra if isinstance(extra, dict) else {},
    )


def load_settings(config_path: str | None = None) -> ProviderSettings:
    path = config_path or CONFIG_PATH
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    defaults = (config.get("agents") or {}).get("defaults") or {}
    presets = config.get("modelPresets") or config.get("model_presets") or {}
    preset = _active_preset(defaults, presets)
    providers = config.get("providers") or {}
    provider_name = _resolve_provider(preset, defaults, providers)
    model = str(preset.get("model") or defaults.get("model") or "")
    provider = providers.get(provider_name) or {}
    base_url = (
        provider.get("apiBase")
        or provider.get("api_base")
        or provider.get("baseUrl")
        or "https://openrouter.ai/api/v1"
    )
    api_key = provider.get("apiKey") or provider.get("api_key") or ""
    extra = provider.get("extraBody") or provider.get("extra_body") or {}
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except ValueError:
            extra = {}
    return _model_override(ProviderSettings(
        provider=provider_name,
        model=model,
        base_url=str(base_url).rstrip("/"),
        api_key=str(api_key),
        extra_body=extra if isinstance(extra, dict) else {},
    ))


def _model_override(base: ProviderSettings) -> ProviderSettings:
    """评测可切被评模型：NANOBOT_CS_MODEL_OVERRIDE=model 或 model@provider。"""
    spec = os.environ.get("NANOBOT_CS_MODEL_OVERRIDE", "").strip()
    if not spec:
        return base
    if "@" in spec:
        model, provider_name = spec.split("@", 1)
        cfg = provider_settings_by_name(provider_name.strip(), model.strip())
        if cfg is None:
            raise ValueError(f"未知模型供应商：{provider_name}")
        return cfg
    return ProviderSettings(
        provider=base.provider, model=spec,
        base_url=base.base_url, api_key=base.api_key,
        extra_body={} if "@cf/" in spec or spec.startswith("glm-") else base.extra_body,
    )


def _cache_path(payload: dict[str, Any]) -> str | None:
    root = os.environ.get("NANOBOT_CS_LLM_CACHE_DIR", "").strip()
    if not root:
        return None
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return os.path.join(root, f"{digest}.json")


def _cache_read(payload: dict[str, Any]) -> dict | None:
    path = _cache_path(payload)
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _cache_write(payload: dict[str, Any], data: dict) -> None:
    path = _cache_path(payload)
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError:
        pass


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    """优先遵守 Retry-After；否则指数退避 + 抖动，避免多进程同步重试。"""
    if response is not None:
        header = response.headers.get("retry-after", "")
        try:
            return min(max(float(header), 1.0), 120.0)
        except ValueError:
            pass
    return min(5 * (2 ** attempt) + random.uniform(0, 2), 120.0)


def _max_attempts() -> int:
    try:
        return max(1, min(int(os.environ.get("NANOBOT_CS_LLM_RETRIES", "5")), 10))
    except ValueError:
        return 5


def _transient(exc: Exception) -> bool:
    """瞬时网络错误（连接/读超时、连接重置）值得重试；鉴权、配额等确定性失败不重试。"""
    if isinstance(exc, httpx.TransportError):
        return True
    text = str(exc).lower()
    return any(sig in text for sig in ("connecttimeout", "readtimeout", "connecterror", "connection reset"))


_THROTTLE_TS: dict[str, float] = {}
_THROTTLE_LOCK: asyncio.Lock | None = None


def _min_interval() -> float:
    """同 provider 两次请求的最小间隔（秒）；0 = 不限流。"""
    try:
        return max(0.0, float(os.environ.get("NANOBOT_CS_LLM_MIN_INTERVAL", "0")))
    except ValueError:
        return 0.0


def _throttle_sync(key: str) -> None:
    interval = _min_interval()
    if interval <= 0:
        return
    wait = _THROTTLE_TS.get(key, 0.0) + interval - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _THROTTLE_TS[key] = time.monotonic()


async def _throttle_async(key: str) -> None:
    global _THROTTLE_LOCK
    interval = _min_interval()
    if interval <= 0:
        return
    if _THROTTLE_LOCK is None:
        _THROTTLE_LOCK = asyncio.Lock()
    async with _THROTTLE_LOCK:
        wait = _THROTTLE_TS.get(key, 0.0) + interval - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        _THROTTLE_TS[key] = time.monotonic()


def _apply_extra_body(payload: dict[str, Any], cfg: ProviderSettings) -> None:
    """供应商级 extraBody（如 OpenRouter 的 reasoning）只补空位，
    不覆盖 desk 自己控制的 model / messages / stream 等字段。"""
    for key, value in (cfg.extra_body or {}).items():
        payload.setdefault(key, value)


def chat(
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.1,
    max_tokens: int = 900,
    timeout: float = 60.0,
    response_format: dict | None = None,
    settings: ProviderSettings | None = None,
) -> LLMResult:
    cfg = settings or load_settings()
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if response_format:
        payload["response_format"] = response_format
    _apply_extra_body(payload, cfg)

    started = time.perf_counter()
    data = _cache_read(payload)
    error_text = ""
    attempts = _max_attempts()
    for attempt in range(attempts if data is None else 0):
        _throttle_sync(f"{cfg.base_url}|{cfg.model}")
        response: httpx.Response | None = None
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(
                    f"{cfg.base_url}/chat/completions",
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {cfg.api_key}",
                        "Content-Type": "application/json",
                    },
                )
            response.raise_for_status()
            data = response.json()
            _cache_write(payload, data)
            break
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429 and attempt < attempts - 1:
                time.sleep(_retry_delay(exc.response, attempt))
                continue
            error_text = f"{type(exc).__name__}: {str(exc)[:300]}"
            break
        except Exception as exc:  # network / auth / quota — surfaced to the trace
            if _transient(exc) and attempt < attempts - 1:
                # 网络抖动（连接超时/重置）不应报废整轮对话：退避后重试。
                time.sleep(_retry_delay(None, attempt))
                continue
            error_text = f"{type(exc).__name__}: {str(exc)[:300]}"
            break
    if data is None:
        return LLMResult(
            model=cfg.model,
            provider=cfg.provider,
            latency_ms=int((time.perf_counter() - started) * 1000),
            error=error_text,
        )

    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    usage = data.get("usage") or {}
    return LLMResult(
        text=str(message.get("content") or "").strip(),
        model=str(data.get("model") or cfg.model),
        provider=cfg.provider,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        latency_ms=int((time.perf_counter() - started) * 1000),
        raw_usage=usage,
    )


async def astream(
    messages: list[dict[str, Any]],
    *,
    out: LLMResult | None = None,
    temperature: float = 0.1,
    max_tokens: int = 900,
    timeout: float = 60.0,
    settings: ProviderSettings | None = None,
) -> AsyncIterator[str]:
    """Yield answer deltas; ``out`` is filled in as the stream progresses.

    Streaming exists for first-token latency, so the caller gets text as it
    arrives while the same object ends up carrying tokens/latency/error for the
    trace — one completion, one accounting record.
    """
    cfg = settings or load_settings()
    result = out if out is not None else LLMResult()
    result.model = cfg.model
    result.provider = cfg.provider
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    _apply_extra_body(payload, cfg)

    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            # 429 指数退避：免费供应商按分钟限流，响应头阶段重试是安全的（未消费 body）。
            for attempt in range(3):
                response = await client.post(
                    f"{cfg.base_url}/chat/completions",
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {cfg.api_key}",
                        "Content-Type": "application/json",
                    },
                )
                if response.status_code == 429 and attempt < 2:
                    await asyncio.sleep(10 * (attempt + 1))
                    continue
                response.raise_for_status()
                break
            async with response:
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    chunk_text = line[5:].strip()
                    if not chunk_text or chunk_text == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(chunk_text)
                    except ValueError:
                        continue
                    usage = chunk.get("usage") or {}
                    if usage:
                        result.raw_usage = usage
                        result.prompt_tokens = int(usage.get("prompt_tokens") or 0)
                        result.completion_tokens = int(usage.get("completion_tokens") or 0)
                    for choice in chunk.get("choices") or []:
                        piece = ((choice.get("delta") or {}).get("content")) or ""
                        if piece:
                            result.text += piece
                            yield piece
    except Exception as exc:  # network / auth / quota — surfaced to the trace
        result.error = f"{type(exc).__name__}: {str(exc)[:300]}"
    finally:
        result.latency_ms = int((time.perf_counter() - started) * 1000)


async def achat(
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.1,
    max_tokens: int = 900,
    timeout: float = 60.0,
    response_format: dict | None = None,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
    settings: ProviderSettings | None = None,
    on_text: Any = None,
) -> LLMResult:
    """一次补全，带备用模型降级。

    主模型超时/报错时，若配置了 ``NANOBOT_CS_FALLBACK_MODEL``，用另一个模型
    非流式重试一次（不再推 delta，避免 SSE 重复输出）；两次都失败才把错误
    交给上层兜底。这样单供应商抖动不会直接变成客服空回复。
    """
    common = dict(
        temperature=temperature, max_tokens=max_tokens, timeout=timeout,
        response_format=response_format, tools=tools, tool_choice=tool_choice,
        settings=settings,
    )
    result = await _achat_once(messages, on_text=on_text, **common)
    if not result.error:
        return result
    fallback_model = os.environ.get("NANOBOT_CS_FALLBACK_MODEL", "").strip()
    if not fallback_model or settings is not None:
        return result
    try:
        base = load_settings()
        backup = ProviderSettings(
            provider=base.provider, model=fallback_model,
            base_url=base.base_url, api_key=base.api_key,
            extra_body=base.extra_body,
        )
        retried = await _achat_once(
            messages, on_text=None,
            **{**common, "settings": backup},
        )
        if not retried.error:
            retried.provider = f"{base.provider}+fallback:{fallback_model}"
            return retried
    except Exception:
        pass
    return result


async def _achat_once(
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.1,
    max_tokens: int = 900,
    timeout: float = 60.0,
    response_format: dict | None = None,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
    settings: ProviderSettings | None = None,
    on_text: Any = None,
) -> LLMResult:
    """单次补全实现；``on_text`` 存在时走 SSE 流式。"""
    cfg = settings or load_settings()
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": bool(on_text),
    }
    if on_text:
        payload["stream_options"] = {"include_usage": True}
    if response_format:
        payload["response_format"] = response_format
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"
    _apply_extra_body(payload, cfg)

    started = time.perf_counter()
    if on_text:
        return await _achat_stream(
            cfg, payload, on_text, started=started, timeout=timeout,
        )

    try:
        data: dict | None = _cache_read(payload)
        attempts = _max_attempts()
        if data is None:
            async with httpx.AsyncClient(timeout=timeout) as client:
                # 遵守 Retry-After + 抖动退避；命中磁盘缓存则完全不发请求。
                for attempt in range(attempts):
                    await _throttle_async(f"{cfg.base_url}|{cfg.model}")
                    response = await client.post(
                        f"{cfg.base_url}/chat/completions",
                        json=payload,
                        headers={
                            "Authorization": f"Bearer {cfg.api_key}",
                            "Content-Type": "application/json",
                        },
                    )
                    if response.status_code == 429 and attempt < attempts - 1:
                        await asyncio.sleep(_retry_delay(response, attempt))
                        continue
                    response.raise_for_status()
                    data = response.json()
                    _cache_write(payload, data)
                    break
    except Exception as exc:
        # 429 已在循环内重试；这里兜住网络抖动等瞬时错误，退避后同步重发一次，
        # 避免单供应商抖动直接降级为兜底回复。
        if _transient(exc):
            try:
                async with httpx.AsyncClient(timeout=timeout) as retry_client:
                    await _throttle_async(f"{cfg.base_url}|{cfg.model}")
                    response = await retry_client.post(
                        f"{cfg.base_url}/chat/completions",
                        json=payload,
                        headers={
                            "Authorization": f"Bearer {cfg.api_key}",
                            "Content-Type": "application/json",
                        },
                    )
                    response.raise_for_status()
                    data = response.json()
                    _cache_write(payload, data)
                if data is not None:
                    choice = (data.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    usage = data.get("usage") or {}
                    raw_calls = message.get("tool_calls") or []
                    return LLMResult(
                        text=str(message.get("content") or "").strip(),
                        model=str(data.get("model") or cfg.model),
                        provider=cfg.provider,
                        prompt_tokens=int(usage.get("prompt_tokens") or 0),
                        completion_tokens=int(usage.get("completion_tokens") or 0),
                        latency_ms=int((time.perf_counter() - started) * 1000),
                        raw_usage=usage,
                        tool_calls=[
                            {
                                "id": str(call.get("id") or ""),
                                "type": "function",
                                "function": {
                                    "name": str((call.get("function") or {}).get("name") or ""),
                                    "arguments": str((call.get("function") or {}).get("arguments") or ""),
                                },
                            }
                            for call in raw_calls
                        ],
                        finish_reason=str(choice.get("finish_reason") or ""),
                    )
            except Exception:
                pass
        return LLMResult(
            model=cfg.model,
            provider=cfg.provider,
            latency_ms=int((time.perf_counter() - started) * 1000),
            error=f"{type(exc).__name__}: {str(exc)[:300]}",
        )
    if data is None:
        return LLMResult(
            model=cfg.model,
            provider=cfg.provider,
            latency_ms=int((time.perf_counter() - started) * 1000),
            error="HTTPStatusError: 429 Too Many Requests（重试后仍被限流）",
        )

    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    usage = data.get("usage") or {}
    raw_calls = message.get("tool_calls") or []
    tool_calls = [
        {
            "id": str(call.get("id") or ""),
            "type": "function",
            "function": {
                "name": str((call.get("function") or {}).get("name") or ""),
                "arguments": str((call.get("function") or {}).get("arguments") or ""),
            },
        }
        for call in raw_calls
    ]
    return LLMResult(
        text=str(message.get("content") or "").strip(),
        model=str(data.get("model") or cfg.model),
        provider=cfg.provider,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        latency_ms=int((time.perf_counter() - started) * 1000),
        raw_usage=usage,
        tool_calls=tool_calls,
        finish_reason=str(choice.get("finish_reason") or ""),
    )


async def _achat_stream(
    cfg: ProviderSettings,
    payload: dict[str, Any],
    on_text: Any,
    *,
    started: float,
    timeout: float,
) -> LLMResult:
    """Streaming completion: text deltas go to ``on_text`` live; tool-call
    deltas are reassembled by index so native function calling still works."""
    result = LLMResult(model=cfg.model, provider=cfg.provider)
    # index → {"id":…, "name":…, "arguments":"…"}（分片追加）
    partial_calls: dict[int, dict] = {}

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST",
                f"{cfg.base_url}/chat/completions",
                json=payload,
                headers={
                    "Authorization": f"Bearer {cfg.api_key}",
                    "Content-Type": "application/json",
                },
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    chunk_text = line[5:].strip()
                    if not chunk_text or chunk_text == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(chunk_text)
                    except ValueError:
                        continue
                    usage = chunk.get("usage") or {}
                    if usage:
                        result.raw_usage = usage
                        result.prompt_tokens = int(usage.get("prompt_tokens") or 0)
                        result.completion_tokens = int(usage.get("completion_tokens") or 0)
                    for choice in chunk.get("choices") or []:
                        if choice.get("finish_reason"):
                            result.finish_reason = str(choice["finish_reason"])
                        delta = choice.get("delta") or {}
                        piece = delta.get("content") or ""
                        if piece:
                            result.text += piece
                            try:
                                on_text(piece)
                            except Exception:  # 观察者不能打断补全
                                pass
                        for raw in delta.get("tool_calls") or []:
                            index = int(raw.get("index") or 0)
                            slot = partial_calls.setdefault(
                                index, {"id": "", "name": "", "arguments": ""},
                            )
                            if raw.get("id"):
                                slot["id"] = str(raw["id"])
                            fn = raw.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                slot["arguments"] += str(fn["arguments"])
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {str(exc)[:300]}"
    finally:
        result.latency_ms = int((time.perf_counter() - started) * 1000)

    result.tool_calls = [
        {
            "id": slot["id"] or f"call_{index}",
            "type": "function",
            "function": {"name": slot["name"], "arguments": slot["arguments"]},
        }
        for index, slot in sorted(partial_calls.items())
    ]
    if result.text:
        result.text = result.text.strip()
    return result
