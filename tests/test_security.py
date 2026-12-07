"""鉴权边界单元测试：未登录拒绝、管理员令牌、身份一致性。"""

from __future__ import annotations

import os

import pytest
from fastapi import HTTPException

from queryweave.customer_service import auth as auth_module
from queryweave.api.security import require_admin, require_auth, require_write_scope


class _Headers:
    def __init__(self, authorization: str = ""):
        self.headers = {"authorization": authorization}


def test_require_auth_rejects_missing_token():
    with pytest.raises(HTTPException) as exc:
        require_auth(_Headers())
    assert exc.value.status_code == 401


def test_require_write_scope_rejects_cross_customer(monkeypatch):
    monkeypatch.setattr("queryweave.api.security.auth.resolve", lambda token: {"customer_id": "C1"})
    with pytest.raises(HTTPException) as exc:
        require_write_scope(_Headers("Bearer token"), customer_id="C2")
    assert exc.value.status_code == 403


def test_require_write_scope_accepts_own_customer(monkeypatch):
    monkeypatch.setattr("queryweave.api.security.auth.resolve", lambda token: {"customer_id": "C1"})
    identity = require_write_scope(_Headers("Bearer token"), customer_id="C1")
    assert identity["customer_id"] == "C1"


def test_require_admin_with_expected_token(monkeypatch):
    monkeypatch.setenv("NANOBOT_CS_ADMIN_TOKEN", "secret-token")
    identity = require_admin(_Headers("Bearer secret-token"))
    assert identity["mode"] == "admin-token"


def test_require_admin_rejects_wrong_token_in_prod(monkeypatch):
    monkeypatch.setenv("NANOBOT_CS_ADMIN_TOKEN", "secret-token")
    monkeypatch.setattr(auth_module, "DEV_MODE", False)
    with pytest.raises(HTTPException) as exc:
        require_admin(_Headers("Bearer wrong"))
    assert exc.value.status_code == 403
