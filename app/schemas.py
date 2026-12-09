"""Схемы API: какие запросы принимаем и какие ответы возвращаем."""

from datetime import date, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PromotionCount = Annotated[int, Field(strict=True, ge=0)]


class PredictRequest(BaseModel):
    # [К КОДУ] Магазин и категория выбирают историю. В 17 признаков Ridge их ID не входят.
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"store_nbr": 1, "family": "BEVERAGES", "horizon": 16}]},
    )
    store_nbr: int = Field(strict=True, ge=1, le=54, description="Номер магазина")
    family: str = Field(strict=True, min_length=1, max_length=80, description="Категория, например BEVERAGES")
    horizon: int = Field(default=16, strict=True, ge=1, le=16, description="Число дней прогноза")
    onpromotion: list[PromotionCount] | None = Field(
        default=None, min_length=1, max_length=16,
        description="Необязательный план промо: по одному числу на каждый будущий день. Без него берём сохранённый план.",
    )

    @field_validator("family")
    @classmethod
    def normalize_family(cls, value):
        value = value.strip().upper()
        if not value:
            raise ValueError("Название категории не должно быть пустым")
        return value

    @model_validator(mode="after")
    def check_promotion_length(self):
        if self.onpromotion is not None and len(self.onpromotion) != self.horizon:
            raise ValueError("Длина onpromotion должна совпадать с horizon")
        return self


class ForecastDay(BaseModel):
    date: date
    sales: float = Field(ge=0, allow_inf_nan=False, description="Прогноз продаж в исходной шкале")
    onpromotion: int = Field(ge=0)


class PredictResponse(BaseModel):
    store_nbr: int
    family: str
    horizon: int
    cutoff: date
    model_version: str
    promotion_source: Literal["saved_plan", "request"]
    forecast: list[ForecastDay]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str
    cutoff: date | None = None
    forecast_start: date | None = None
    forecast_end: date | None = None


class ErrorResponse(BaseModel):
    detail: str
    errors: list[dict[str, str]] = Field(default_factory=list)


class ModelInfoResponse(BaseModel):
    model_version: str
    trained_at: datetime
    trained_through: date
    target: str
    features: list[str]
    business_horizon: int
    training_horizon: int
    series_count: int
    training: dict[str, int]
    evaluations: dict[str, Any]
    data_version: dict[str, str]
    packages: dict[str, str]
    acceptance: dict[str, Any]
    evaluation_note: str
    available_stores: list[int]
    available_families: list[str]
