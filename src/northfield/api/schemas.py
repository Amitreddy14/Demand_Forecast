"""Request and response models. They validate input and document every field in the OpenAPI page (/docs)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Mechanic = Literal["TPR", "display", "feature", "feature_display", "multibuy"]


class WeekForecast(BaseModel):
    target_week: int = Field(description="Walmart week id of the forecast week")
    week_start: str = Field(description="first day of the week (YYYY-MM-DD)")
    horizon: int = Field(description="weeks ahead of the forecast origin (1-12)")
    promo_mechanic: str | None = Field(description="planned promotion that week, if any")
    promo_depth: float
    forecast: float = Field(description="expected units")
    lo80: float
    hi80: float = Field(description="80% range: actual sales fall inside about 80% of the time")
    lo90: float
    hi90: float
    recommended_order: int = Field(description="top of the 80% range, rounded up: the order level used in the cost study")
    current_rule: float = Field(description="the planner's rule the model is compared with")
    actual_units: float | None = Field(description="recorded sales, when the week is already in the data")


class SeriesForecast(BaseModel):
    sku_id: str
    store_id: str
    dept_id: str
    category_id: str
    origin_week: int
    model_version: str
    weeks: list[WeekForecast]


class OrderLine(BaseModel):
    sku_id: str
    store_id: str
    dept_id: str
    target_week: int
    promo_mechanic: str | None
    forecast: float
    lo80: float
    hi80: float
    recommended_order: int


class OrdersPage(BaseModel):
    total: int
    offset: int
    limit: int
    total_recommended_units: int
    lines: list[OrderLine]


class ScenarioRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "sku_id": "FOODS_3_090", "store_id": "CA_1", "target_week": 11607,
        "mechanic": "feature_display", "depth": 0.2}})
    sku_id: str = Field(min_length=3, max_length=40)
    store_id: str = Field(min_length=3, max_length=10)
    target_week: int
    mechanic: Mechanic | None = Field(default=None, description="promotion to test; null = remove any promotion")
    depth: float = Field(default=0.0, ge=0.0, le=0.5, description="discount as a fraction, 0.2 = 20% off")


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    """Every error the API raises itself has this shape."""
    error: ErrorBody


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class AgentRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"messages": [
        {"role": "user", "content": "How much FOODS_3_090 should CA_1 order next week?"}]}})
    messages: list[ChatMessage] = Field(min_length=1, max_length=30)
