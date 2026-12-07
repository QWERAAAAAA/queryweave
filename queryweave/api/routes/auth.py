"""认证端点：演示账号、验证码登录/验证/登出、当前身份。"""

from __future__ import annotations

from fastapi import APIRouter, Request

from queryweave.customer_service import auth

from ..schemas import ChallengeRequest, VerifyRequest
from ..security import require_auth

router = APIRouter(tags=["auth"])


@router.get("/v1/auth/demo-accounts")
def demo_accounts() -> dict:
    return {"accounts": auth.demo_accounts()}


@router.post("/v1/auth/challenge")
def challenge(payload: ChallengeRequest) -> dict:
    return auth.challenge(payload.phone)


@router.post("/v1/auth/verify")
def verify(payload: VerifyRequest) -> dict:
    return auth.verify(payload.phone, payload.code)


@router.post("/v1/auth/logout")
def logout(request: Request) -> dict:
    header = request.headers.get("authorization", "")
    return auth.logout(header[7:].strip() if header.lower().startswith("bearer ") else "")


@router.get("/v1/auth/me")
def me(request: Request) -> dict:
    return require_auth(request)
