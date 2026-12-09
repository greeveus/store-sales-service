r"""API прогноза продаж. Запуск из корня проекта:
 .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8077
"""

from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.features import FEATURE_NAMES, predict_sales
from app.schemas import (
    ErrorResponse, ForecastDay, HealthResponse, ModelInfoResponse,
    PredictRequest, PredictResponse,
)

ROOT = Path(__file__).resolve().parent.parent
LOG = logging.getLogger(__name__)


@dataclass
class LoadedArtifacts:
    model: Pipeline
    metadata: dict[str, Any]
    history: np.ndarray
    promotions: np.ndarray
    dates: pd.DatetimeIndex
    holidays: list[str]
    lookup: dict[tuple[int, str], int]


def load_artifacts(directory):
    # [К КОДУ] Загружаем готовый Pipeline и рабочую историю. Обучение здесь не выполняется.
    model = joblib.load(directory / "model.joblib")
    context = joblib.load(directory / "history.joblib")
    metadata = json.loads((directory / "meta.json").read_text(encoding="utf-8-sig"))
    if not isinstance(model, Pipeline) or model.n_features_in_ != len(FEATURE_NAMES):
        raise ValueError("Артефакт должен содержать Pipeline с 17 признаками")
    if metadata["features"] != FEATURE_NAMES or metadata["business_horizon"] != 16:
        raise ValueError("Метаданные не соответствуют текущему сервису")
    history = np.asarray(context["history"], dtype=float)
    promotions = np.asarray(context["promotions"], dtype=float)
    dates = pd.DatetimeIndex(context["dates"])
    series_count = metadata["series_count"]
    if history.shape != (28, series_count) or promotions.shape != (16, series_count):
        raise ValueError("Неверные размеры истории или плана промо")
    if (not np.isfinite(history).all() or (history < 0).any()
            or not np.isfinite(promotions).all() or (promotions < 0).any()
            or not np.equal(promotions, np.floor(promotions)).all()):
        raise ValueError("История или промо содержат недопустимые значения")
    cutoff = pd.Timestamp(context["cutoff"])
    if not dates.equals(pd.date_range(cutoff + pd.Timedelta(days=1), periods=16)):
        raise ValueError("Будущие даты не следуют непосредственно после истории")
    if cutoff != pd.Timestamp(metadata["trained_through"]):
        raise ValueError("Дата истории не совпадает с метаданными")
    lookup = {(int(row["store_nbr"]), row["family"]): index
              for index, row in enumerate(context["series"])}
    if len(lookup) != series_count or len(context["series"]) != series_count:
        raise ValueError("Не совпадает количество рядов в истории")
    return LoadedArtifacts(model, metadata, history, promotions, dates,
                           context["holidays"], lookup)


def create_app(artifacts_dir=None):
    # [К КОДУ] По умолчанию читаем artifacts рядом с кодом; другой путь можно задать переменной.
    directory = Path(artifacts_dir or os.environ.get("ARTIFACTS_DIR", ROOT / "artifacts"))

    @asynccontextmanager
    async def lifespan(application):
        try:
            application.state.artifacts = load_artifacts(directory)
        except Exception:
            application.state.artifacts = None
            LOG.exception("Не удалось загрузить артефакты модели из %s", directory)
        yield
        application.state.artifacts = None

    application = FastAPI(
        title="Сервис прогноза продаж — Группа 8", version="1.0.0", lifespan=lifespan,
        description="Прогноз дневных продаж магазина и категории на 1–16 дней после сохранённой даты отсечения.",
    )
    application.state.artifacts = None

    # [К КОДУ] Все ошибки API имеют единый JSON-формат; ошибки входных данных возвращают 422.
    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exception: RequestValidationError):
        errors = [{"field": ".".join(map(str, item["loc"])), "message": item["msg"]}
                  for item in exception.errors()]
        return JSONResponse(status_code=422, content=ErrorResponse(
            detail="Некорректный запрос", errors=errors
        ).model_dump())

    @application.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exception: StarletteHTTPException):
        return JSONResponse(status_code=exception.status_code,
                            content=ErrorResponse(detail=str(exception.detail)).model_dump(),
                            headers=exception.headers)

    def ready_artifacts():
        loaded = application.state.artifacts
        if loaded is None:
            raise HTTPException(status_code=503, detail="Модель не загружена. Проверьте артефакты и перезапустите сервис.")
        return loaded

    @application.get("/health", response_model=HealthResponse,
                     responses={503: {"model": HealthResponse}}, tags=["Состояние"])
    def health():
        # [К КОДУ] Проверяем, загрузилась ли модель. 503 означает, что сервис не готов прогнозировать.
        loaded = application.state.artifacts
        if loaded is None:
            return JSONResponse(status_code=503, content=HealthResponse(
                status="degraded", model_loaded=False, model_version="unknown"
            ).model_dump(mode="json"))
        return HealthResponse(
            status="ok", model_loaded=True, model_version=loaded.metadata["model_version"],
            cutoff=loaded.metadata["trained_through"], forecast_start=loaded.dates[0].date(),
            forecast_end=loaded.dates[-1].date(),
        )

    @application.get("/model-info", response_model=ModelInfoResponse,
                     responses={503: {"model": ErrorResponse}}, tags=["Состояние"])
    def model_info():
        loaded = ready_artifacts()
        return {**loaded.metadata,
                "available_stores": sorted({store for store, _ in loaded.lookup}),
                "available_families": sorted({family for _, family in loaded.lookup})}

    @application.post("/predict", response_model=PredictResponse, tags=["Прогноз"],
                      responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
                                 500: {"model": ErrorResponse}})
    def predict(payload: PredictRequest):
        loaded = ready_artifacts()
        # [К КОДУ] ID магазина и категории выбирают столбец истории, а не новые признаки Ridge.
        index = loaded.lookup.get((payload.store_nbr, payload.family))
        if index is None:
            raise HTTPException(status_code=422, detail="Неизвестная пара магазин-категория. Доступные значения есть в /model-info.")
        horizon = payload.horizon
        dates = loaded.dates[:horizon]
        promotions = (loaded.promotions[:horizon, [index]] if payload.onpromotion is None
                      else np.asarray(payload.onpromotion, dtype=float).reshape(horizon, 1))
        # [К КОДУ] Признаки рассчитываются той же функцией, что при обучении; ответ уже в продажах.
        try:
            sales = predict_sales(loaded.model, loaded.history[:, [index]], dates,
                                  promotions, loaded.holidays)[:, 0]
            if not np.isfinite(sales).all():
                raise ValueError("Неконечный прогноз")
        except Exception:
            LOG.exception("Ошибка расчёта прогноза")
            raise HTTPException(status_code=500, detail="Не удалось рассчитать прогноз") from None
        return PredictResponse(
            store_nbr=payload.store_nbr, family=payload.family, horizon=horizon,
            cutoff=loaded.metadata["trained_through"], model_version=loaded.metadata["model_version"],
            promotion_source="saved_plan" if payload.onpromotion is None else "request",
            forecast=[ForecastDay(date=day.date(), sales=round(float(value), 6), onpromotion=int(promo))
                      for day, value, promo in zip(dates, sales, promotions[:, 0])],
        )

    return application


app = create_app()
