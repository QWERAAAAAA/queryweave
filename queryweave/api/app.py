"""应用工厂：组装路由、静态控制台与生命周期。

模块职责：
- ``api/schemas.py`` —— 请求模型
- ``api/security.py`` —— 三层鉴权
- ``api/sse.py`` —— 事件总线与会话单飞
- ``api/badcases.py`` —— Bad Case 领域服务
- ``api/routes/*`` —— 按业务域拆分的 44 个端点
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from queryweave.customer_service import seed as seed_module

from .routes import ROUTERS

STATIC_DIR = Path(__file__).parent.parent / "api_fast" / "static"


def create_app() -> FastAPI:
    # 幂等补种政策文档（不重置业务数据）；新政策上线即生效。
    try:
        seed_module.ensure_docs()
    except Exception:
        pass

    app = FastAPI(
        title="QueryWeave · 电商售后客服 Agent",
        version="0.1.0",
        description="电商售后客服 Agent：对话（JSON/SSE）+ 审计视图 + Agent 评测",
    )
    for router in ROUTERS:
        app.include_router(router)

    if STATIC_DIR.is_dir():
        app.mount("/console", StaticFiles(directory=STATIC_DIR, html=True), name="console")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
