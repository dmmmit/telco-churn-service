"""Локальный сервис оценки риска оттока."""

from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger("uvicorn.error")
Money = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tenure: Annotated[int, Field(ge=0)]
    MonthlyCharges: Money
    TotalCharges: Money | None
    Contract: Literal["Month-to-month", "One year", "Two year"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    PaperlessBilling: Literal["Yes", "No"]


class Prediction(BaseModel):
    probability: float
    prediction: Literal[0, 1]
    model_version: str


def create_app(directory: Path | None = None):
    model_dir = directory or Path(os.environ.get("CHURN_ARTIFACT_DIR", ROOT / "artifacts" / "1.1.0"))

    @asynccontextmanager
    async def lifespan(app):
        app.state.release = None
        try:
            meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
            pipeline = joblib.load(model_dir / "pipeline.joblib")
            if list(Customer.model_fields) != meta["features"] or list(pipeline.feature_names_in_) != meta["features"]:
                raise ValueError("Схема модели не совпадает с контрактом")
            if not 0 <= meta["threshold"] <= 1 or not meta["model_version"]:
                raise ValueError("Неверный порог или версия модели")
            app.state.release = (meta, pipeline)
        except Exception as exc:
            LOGGER.error("Загрузка модели завершилась ошибкой: %s", type(exc).__name__)
        yield

    app = FastAPI(title="Оценка риска оттока", version="1", lifespan=lifespan)

    @app.middleware("http")
    async def write_log(request: Request, call_next):
        start = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            release = request.app.state.release
            LOGGER.info(json.dumps({
                "method": request.method, "path": request.url.path, "status": status,
                "time_ms": round((perf_counter() - start) * 1000, 2),
                "model_version": release[0]["model_version"] if release else None,
            }))

    def loaded(request: Request):
        if request.app.state.release is None:
            raise HTTPException(503, "Модель недоступна")
        return request.app.state.release

    @app.get("/health")
    def health(request: Request):
        meta, _ = loaded(request)
        return {"status": "ok", "model_version": meta["model_version"]}

    @app.get("/model-info")
    def model_info(request: Request):
        meta, _ = loaded(request)
        return meta

    @app.post("/predict", response_model=Prediction)
    def predict(customer: Customer, request: Request):
        meta, pipeline = loaded(request)
        row = customer.model_dump()
        if (row["InternetService"] == "No") != (row["TechSupport"] == "No internet service"):
            raise HTTPException(422, "Значения InternetService и TechSupport противоречат друг другу")
        frame = pd.DataFrame([row], columns=meta["features"])
        frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
        probability = float(pipeline.predict_proba(frame)[0, 1])
        return Prediction(probability=probability, prediction=int(probability >= meta["threshold"]),
                          model_version=meta["model_version"])

    return app


app = create_app()
