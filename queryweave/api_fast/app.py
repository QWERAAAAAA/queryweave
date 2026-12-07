"""兼容入口：真实实现已迁移到 :mod:`queryweave.api.app`。

保留此模块是为了不破坏 ``uvicorn queryweave.api_fast.app:app`` 等旧启动方式。
新代码请直接使用 ``python -m queryweave.api_fast`` 或 ``queryweave.api.app``。
"""

from queryweave.api.app import app, create_app

__all__ = ["app", "create_app"]
