import json
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from app.ml import anomaly, classifier, recommender

router = APIRouter(prefix="/api/ml", tags=["Classical ML"])
SAMPLES = Path(__file__).resolve().parents[2] / "sample_data"


class ZeroShotReq(BaseModel):
    text: str
    labels: list[str]


class TrainReq(BaseModel):
    name: str
    texts: list[str]
    labels: list[str]


class PredictReq(BaseModel):
    name: str
    texts: list[str]


class InteractReq(BaseModel):
    user_id: str
    item_id: str
    action: str = "like"


class TextAnomalyReq(BaseModel):
    texts: list[str]
    threshold: float = 1.5


@router.post("/classify/zero-shot")
def zero_shot(req: ZeroShotReq):
    return {"scores": classifier.zero_shot(req.text, req.labels)}


@router.post("/classify/train")
def train(req: TrainReq):
    if len(req.texts) != len(req.labels):
        raise HTTPException(400, "texts and labels must be the same length")
    try:
        return classifier.train(req.name, req.texts, req.labels)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/classify/sample-dataset")
def sample_dataset():
    return json.loads((SAMPLES / "support_tickets.json").read_text())


@router.post("/classify/predict")
def predict(req: PredictReq):
    try:
        return {"predictions": classifier.predict(req.name, req.texts)}
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/classify/models")
def models():
    return {"models": classifier.list_models()}


@router.get("/recs/catalog")
def catalog():
    return {"items": recommender.catalog()[0]}


@router.post("/recs/interact")
def interact(req: InteractReq):
    recommender.record_interaction(req.user_id, req.item_id, req.action)
    return recommender.recommend_for_user(req.user_id)


@router.get("/recs/user/{user_id}")
def for_user(user_id: str, k: int = 6):
    return recommender.recommend_for_user(user_id, k)


@router.get("/recs/similar/{item_id}")
def similar(item_id: str, k: int = 4):
    return {"items": recommender.similar_items(item_id, k)}


@router.get("/recs/search")
def search(q: str, k: int = 5):
    return {"items": recommender.search(q, k)}


@router.post("/anomaly/csv")
def anomaly_csv(file: UploadFile = File(...), contamination: float = Form(0.05)):
    try:
        return anomaly.detect_tabular(file.file.read(), contamination)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/anomaly/sample")
def anomaly_sample(contamination: float = 0.05):
    return anomaly.detect_tabular((SAMPLES / "transactions.csv").read_bytes(), contamination)


@router.post("/anomaly/text")
def anomaly_text(req: TextAnomalyReq):
    return {"results": anomaly.detect_text(req.texts, req.threshold)}


@router.get("/anomaly/usage")
def anomaly_usage():
    return {"anomalies": anomaly.usage_anomalies()}
