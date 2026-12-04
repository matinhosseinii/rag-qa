from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictBool, model_validator


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DocumentType(StrEnum):
    PAGE = "page"
    ATTACHMENT = "attachment"


class DocumentKey(WireModel):
    type: DocumentType
    id: UUID


class PageMetadata(WireModel):
    type: Literal[DocumentType.PAGE]
    id: UUID
    space_id: UUID
    parent_id: UUID | None
    title: str = Field(min_length=1)
    version: int = Field(ge=1)
    author_id: UUID
    restriction_enabled: bool
    created_at: datetime
    updated_at: datetime
    deleted_at: datetime | None


class AttachmentMetadata(WireModel):
    type: Literal[DocumentType.ATTACHMENT]
    id: UUID
    page_id: UUID
    filename: str = Field(min_length=1)
    content_type: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    uploaded_by: UUID
    created_at: datetime
    deleted_at: datetime | None


DocumentMetadata = Annotated[
    PageMetadata | AttachmentMetadata, Field(discriminator="type")
]


class DocumentPage(WireModel):
    items: list[DocumentMetadata]
    next_cursor: str | None = None


class ChangeEvent(WireModel):
    sequence: int
    event_type: str = Field(min_length=1)
    resource_type: str = Field(min_length=1)
    resource_id: UUID
    payload: dict[str, JsonValue]
    created_at: datetime


class ChangePage(WireModel):
    items: list[ChangeEvent]
    next_after: int
    checkpoint: int


class PermissionDocument(DocumentKey):
    pass


class BatchPermissionRequest(WireModel):
    user_id: UUID
    documents: list[PermissionDocument] = Field(min_length=1, max_length=100)


class PermissionResult(DocumentKey):
    allowed: StrictBool


class BatchPermissionResponse(WireModel):
    results: list[PermissionResult]


class UserGroup(WireModel):
    id: UUID
    name: str = Field(min_length=1)


class UserStatus(WireModel):
    id: UUID
    username: str = Field(min_length=1)
    role: Literal["admin", "editor", "viewer"]
    is_active: StrictBool
    created_at: datetime
    groups: list[UserGroup]


class VerifiedIdentity(WireModel):
    user_id: UUID


class IdentityClaims(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sub: UUID
    iss: str = Field(min_length=1)
    aud: str | list[str]
    exp: int
    iat: int
    jti: str = Field(min_length=1)

    @model_validator(mode="after")
    def expiration_follows_issue_time(self) -> "IdentityClaims":
        if self.exp <= self.iat:
            raise ValueError("exp must be later than iat")
        return self
