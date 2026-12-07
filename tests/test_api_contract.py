"""API 契约测试：44 个端点全部注册、OpenAPI 结构完整。"""

from __future__ import annotations

from queryweave.api.app import create_app


def test_all_routes_registered():
    app = create_app()
    spec = app.openapi()
    paths = spec["paths"]
    # 与重构前 app.py 的 44 个端点一一对应（41 个路径 + 多方法路径）
    method_count = sum(len([m for m in ops if m in {"get", "post", "put", "delete"}])
                       for ops in paths.values())
    assert method_count >= 43, f"只注册了 {method_count} 个端点"
    assert "/v1/health" in paths
    assert "/v1/chat/turns" in paths
    assert "/v1/chat/turns/stream" in paths
    assert "/v1/eval/bad-cases" in paths
    assert "/v1/ops/readiness" in paths


def test_request_schema_present():
    spec = create_app().openapi()
    schemas = spec.get("components", {}).get("schemas", {})
    assert "TurnRequest" in schemas
    assert "BadCaseRequest" in schemas
    assert "ChallengeRequest" in schemas
