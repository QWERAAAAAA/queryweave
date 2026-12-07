"""QueryWeave HTTP API 层。

分层约定：
- ``schemas`` —— Pydantic 请求模型
- ``security`` —— 鉴权与资源归属校验
- ``sse`` —— SSE 事件总线与会话单飞
- ``badcases`` —— Bad Case 领域服务
- ``routes`` —— 按业务域拆分的路由模块
- ``app`` —— 应用工厂与全局 app 实例
"""

from .app import app, create_app

__all__ = ["app", "create_app"]
