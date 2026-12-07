"""SSE 事件总线：把 turn coroutine 的事件推送到浏览器。

事件先入内存队列，响应再逐条读出——慢消费者不会阻塞工作流自身进度。
"""

from __future__ import annotations

import asyncio
import contextlib
import json

from sse_starlette.sse import EventSourceResponse

# 同一会话同一时刻只跑一轮：按 session_id 单飞。
# 事件循环单线程，dict 读写无 await 间隙，无需额外加锁。
_session_locks: dict[str, asyncio.Lock] = {}


def session_lock(session_id: str) -> asyncio.Lock:
    lock = _session_locks.get(session_id)
    if lock is None:
        lock = asyncio.Lock()
        _session_locks[session_id] = lock
    return lock


def event_source(run_turn) -> EventSourceResponse:
    """把接收 sink 的协程适配成 SSE 响应。"""
    queue: asyncio.Queue[dict | None] = asyncio.Queue()

    def sink(event: dict) -> None:
        queue.put_nowait(event)

    async def run() -> None:
        try:
            payload = await run_turn(sink)
            queue.put_nowait({"event": "done", **payload})
        except Exception as exc:  # 失败的 turn 是事件，不是 500
            queue.put_nowait({"event": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            queue.put_nowait(None)

    async def events():
        task = asyncio.create_task(run())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                kind = item.pop("event", "message")
                yield {"event": kind, "data": json.dumps(item, ensure_ascii=False)}
        finally:
            if not task.done():
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    return EventSourceResponse(
        events(),
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
