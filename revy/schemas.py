"""Typed structures for document extraction and assistant responses."""
from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator


def _coerce_amount(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    cleaned = value.strip().replace(",", "")
    negative = cleaned.startswith("(") and cleaned.endswith(")")
    cleaned = cleaned.strip("()")
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if not match:
        return None
    amount = float(match.group(0))
    return -abs(amount) if negative else amount


class LineItem(BaseModel):
    date: str | None = None
    description: str | None = None
    vendor: str | None = None
    amount: float | None = None
    currency: str | None = None
    category: str | None = None
    page: int | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)

    @field_validator("amount", mode="before")
    @classmethod
    def parse_amount(cls, value: Any) -> Any:
        return _coerce_amount(value)


class ChargeExtraction(BaseModel):
    document_type: str | None = None
    vendor_name: str | None = None
    account_holder: str | None = None
    billing_date: str | None = None
    statement_date: str | None = None
    billing_period: str | None = None
    currency: str | None = None
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    amount_due: float | None = None
    selected_charge: LineItem | None = None
    line_items: list[LineItem] = Field(default_factory=list)
    extraction_confidence: float | None = Field(default=None, ge=0, le=1)
    ambiguities: list[str] = Field(default_factory=list)
    raw_notes: list[str] = Field(default_factory=list)

    @field_validator("subtotal", "tax", "total", "amount_due", mode="before")
    @classmethod
    def parse_amount_fields(cls, value: Any) -> Any:
        return _coerce_amount(value)

    @classmethod
    def from_untrusted_json(cls, payload: dict[str, Any]) -> "ChargeExtraction":
        """Validate model output; ignore unknown keys and coerce common amount strings."""
        return cls.model_validate(payload)


class AssistantResult(BaseModel):
    answer: str
    source_names: list[str] = Field(default_factory=list)
    evidence_used: list[str] = Field(default_factory=list)
    confidence: str = "medium"
    caveats: list[str] = Field(default_factory=list)
