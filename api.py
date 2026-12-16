"""Serve the Phase 9 checkpoint locally with FastAPI."""
from pathlib import Path
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from predict import forecast_one, load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    yield
    del app.state.model


app = FastAPI(
    title="Wireless SNR forecast", version="1.0.0", lifespan=lifespan,
    description="Simulated TDL-A channel. Trained at 15 and 30 m/s. "
                "At 40 m/s the LSTM performed worse than repeating the last reading."
)

Reading = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-3.4e38, le=3.4e38)]


class History(BaseModel):
    model_config = ConfigDict(extra="forbid")
    snr_db: list[Reading] = Field(
        min_length=8, max_length=8,
        description="Eight readings in dB, oldest first, taken 0.5 ms apart.",
        examples=[[10.62, 2.01, 10.86, 15.25, 16.69, 16.30, 14.76, 13.67]],
    )


class Forecast(BaseModel):
    predicted_snr_db: float
    horizon_ms: float = 0.5
    model: str = "phase9-lstm"


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, exc: RequestValidationError):
    # Avoid echoing untrusted inputs, including non-serializable NaN values.
    errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health")
def health():
    return {"status": "ready", "model": "phase9-lstm"}


@app.post("/predict", response_model=Forecast)
def predict(history: History, request: Request):
    """Forecast the ninth SNR reading from the previous eight."""
    return Forecast(predicted_snr_db=forecast_one(request.app.state.model, history.snr_db))


WEB = Path(__file__).resolve().parent / "web"
app.mount("/assets", StaticFiles(directory=WEB), name="assets")


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(WEB / "index.html")
