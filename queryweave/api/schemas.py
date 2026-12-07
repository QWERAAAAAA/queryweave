"""HTTP 请求模型（Pydantic）。

所有写端点与对话端点的入参形状集中在此，便于契约演进与文档生成；
响应形状保持各路由内联返回，避免过度抽象。
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class TurnRequest(BaseModel):
    """一轮对话请求；message 与 choice 至少有一个。"""

    message: str = Field(default="", max_length=2000)
    session_id: str = Field(default="web", max_length=120)
    chat_id: str = Field(default="web", max_length=120)
    customer_id: str = Field(default="", max_length=64)
    phone: str = Field(default="", max_length=32)
    choice: str = Field(default="", max_length=64)
    ablations: str | None = Field(default=None, max_length=8)
    request_id: str = Field(default="", max_length=64)

    @model_validator(mode="after")
    def _need_text_or_choice(self) -> "TurnRequest":
        if not self.message.strip() and not self.choice.strip():
            raise ValueError("message 与 choice 不能同时为空")
        return self


class OpenRequest(BaseModel):
    """按已知客户打开会话：无需用户先输入消息。"""

    session_id: str = Field(default="web", max_length=120)
    chat_id: str = Field(default="web", max_length=120)
    customer_id: str = Field(default="", max_length=64)
    phone: str = Field(default="", max_length=32)


class ChallengeRequest(BaseModel):
    phone: str = Field(max_length=32)


class VerifyRequest(BaseModel):
    phone: str = Field(max_length=32)
    code: str = Field(max_length=16)


class ApprovalRequest(BaseModel):
    approver: str = Field(default="人工审批", max_length=64)


class CancelRequest(BaseModel):
    reason: str = Field(default="", max_length=200)


class WritebackRequest(BaseModel):
    """工单结果回写：专员侧处理完后调用。"""

    status: str = Field(default="resolved", max_length=24)
    note: str = Field(default="", max_length=1000)


class HandoffResolveRequest(BaseModel):
    """转人工回写：坐席处理完后调用，结果下一轮注入原会话。"""

    resolution: str = Field(min_length=1, max_length=500)
    note: str = Field(default="", max_length=1000)
    assignee: str = Field(default="", max_length=64)


class BadCaseRequest(BaseModel):
    trace_id: str = Field(max_length=64)
    reason: str = Field(default="", max_length=200)
    note: str = Field(default="", max_length=1000)
    source: str = Field(default="manual", max_length=16)
    assertions: dict = Field(default_factory=dict)


class BadCaseStatusRequest(BaseModel):
    status: str = Field(max_length=24)
    fix_version: str = Field(default="", max_length=64)
    note: str = Field(default="", max_length=500)


class InvestigationOpenRequest(BaseModel):
    order_no: str = Field(max_length=32)
    reason: str = Field(default="", max_length=300)
    session_id: str = Field(default="", max_length=64)


class CarrierReplyRequest(BaseModel):
    outcome: str = Field(max_length=24)
    note: str = Field(default="", max_length=300)


class CaseResolveRequest(BaseModel):
    resolution: str = Field(max_length=24)
    amount_cents: int = Field(default=0, ge=0)
