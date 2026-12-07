"""Anomaly detection: Isolation Forest + z-score for tabular data, embedding distance for text."""
import io

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from app.core.storage import get_store
from app.providers.embeddings import embed_texts


def detect_tabular(csv_bytes: bytes, contamination: float = 0.05, columns: list[str] | None = None) -> dict:
    df = pd.read_csv(io.BytesIO(csv_bytes))
    num = df[columns] if columns else df.select_dtypes(include="number")
    num = num.loc[:, num.nunique() > 1]
    if num.shape[1] == 0:
        raise ValueError("CSV needs at least one numeric column with variation")
    X = StandardScaler().fit_transform(num.fillna(num.median()))
    iso = IsolationForest(contamination=contamination, random_state=42, n_estimators=200).fit(X)
    scores = -iso.score_samples(X)
    flags = iso.predict(X) == -1
    z = np.abs(X)
    rows = []
    for i in range(len(df)):
        top = int(np.argmax(z[i]))
        rows.append({
            "index": i, "anomaly": bool(flags[i]), "score": round(float(scores[i]), 4),
            "top_feature": num.columns[top], "z": round(float(z[i, top]), 2),
            "values": {c: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                       for c, v in df.iloc[i].items()},
        })
    return {"rows": len(df), "features": list(num.columns), "anomalies": int(flags.sum()),
            "contamination": contamination, "results": rows}


def detect_text(texts: list[str], threshold: float = 2.0) -> list[dict]:
    """Flag texts whose embedding is far from the group's centroid (semantic outliers)."""
    vecs = embed_texts(texts)
    centroid = vecs.mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    dist = 1 - vecs @ centroid
    z = (dist - dist.mean()) / (dist.std() or 1)
    return [{"text": t, "distance": round(float(d), 4), "z": round(float(zz), 2), "anomaly": bool(zz > threshold)}
            for t, d, zz in zip(texts, dist, z)]


def usage_anomalies() -> list[dict]:
    """Detect unusual LLM calls (cost/latency spikes) in the app's own usage log."""
    events = get_store().find("usage", 2000)
    if len(events) < 8:
        return []
    df = pd.DataFrame(events)
    feats = df[["latency_ms", "input_tokens", "output_tokens"]].astype(float)
    X = StandardScaler().fit_transform(feats)
    iso = IsolationForest(contamination=0.05, random_state=0).fit(X)
    flags = iso.predict(X) == -1
    return df[flags][["ts", "feature", "model", "latency_ms", "input_tokens", "output_tokens"]].to_dict("records")
