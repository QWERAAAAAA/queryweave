"""FastAPI 路由模块。

按业务域拆分：chat / auth / flows / tickets / badcases / observability。
所有路由只依赖 api.security 的校验函数与 api.schemas 的请求模型。
"""

from . import auth, badcases, chat, flows, observability, tickets

ROUTERS = [
    chat.router,
    auth.router,
    flows.router,
    tickets.router,
    badcases.router,
    observability.router,
]

__all__ = ["ROUTERS"]
