from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field, model_validator

from app.timeseries import forecast as ts

router = APIRouter(prefix="/api/forecast", tags=["Time-series forecasting"])
MAX_UPLOAD = 2 * 1024 * 1024


class Series(BaseModel):
    dates: list[str] = Field(min_length=30, max_length=5000)
    values: list[float] = Field(min_length=30, max_length=5000)
    imputed: list[bool] | None = None

    @model_validator(mode="after")
    def same_length(self):
        if len(self.dates) != len(self.values):
            raise ValueError("dates and values must have the same length")
        return self


class ForecastReq(BaseModel):
    series: Series | None = None
    model: str = "holt_winters"
    horizon: int = Field(30, ge=1, le=180)


class BacktestReq(BaseModel):
    series: Series | None = None
    horizon: int = Field(28, ge=7, le=90)
    folds: int = Field(4, ge=1, le=8)


class AnomalyReq(BaseModel):
    series: Series | None = None
    threshold: float = Field(3.5, ge=2.0, le=10.0)
    window: int = Field(28, ge=7, le=180)


def _series(s: Series | None) -> tuple[dict, list[bool] | None]:
    if s is None:
        sample = ts.sample_series()
        return sample, sample["labels"]
    return s.model_dump(), None


@router.get("/sample")
def sample():
    return {**ts.sample_series(), "models": ts.MODELS}


@router.post("/upload")
async def upload(file: UploadFile = File(...)):
    raw = await file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "CSV must be under 2 MB.")
    try:
        return ts.parse_csv(raw)
    except (ValueError, UnicodeDecodeError) as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:  # noqa: BLE001 - pandas raises many parser errors
        raise HTTPException(400, f"Could not parse CSV: {e}") from e


@router.post("/run")
def run(req: ForecastReq):
    s, _ = _series(req.series)
    try:
        return ts.forecast(s["dates"], s["values"], req.model, req.horizon)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/backtest")
def backtest(req: BacktestReq):
    s, _ = _series(req.series)
    try:
        return ts.backtest(s["values"], req.horizon, req.folds)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/anomalies")
def anomalies(req: AnomalyReq):
    s, labels = _series(req.series)
    res = ts.detect_anomalies(s["dates"], s["values"], req.threshold, req.window, s.get("imputed"))
    if labels is not None:
        res["score"] = ts.score_detection(res["flags"], labels)
    return res
