"""Text classification: embedding-based zero-shot + a trainable supervised classifier."""
import json
import re
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from app.config import get_settings
from app.core.auth import user_scope
from app.providers.embeddings import embed_texts


def zero_shot(text: str, labels: list[str]) -> list[dict]:
    """Rank labels by cosine similarity between the text and a natural-language label description."""
    vecs = embed_texts([text] + [f"This text is about {lbl}." for lbl in labels])
    sims = vecs[1:] @ vecs[0]
    probs = np.exp(sims * 20) / np.exp(sims * 20).sum()  # temperature-scaled softmax
    order = np.argsort(-probs)
    return [{"label": labels[i], "score": round(float(probs[i]), 4)} for i in order]


def _model_path(name: str):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("Model name may only contain letters, digits, '-' and '_'")
    d = _models_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.joblib"


def _models_dir():
    uid = user_scope()
    return get_settings().data_dir / "models" / (f"users/{uid}" if uid else "")


def train(name: str, texts: list[str], labels: list[str]) -> dict:
    """Fine-tune a lightweight head (logistic regression) on top of frozen pre-trained embeddings."""
    if len(set(labels)) < 2:
        raise ValueError("Need at least 2 distinct labels")
    start = time.perf_counter()
    X = embed_texts(texts)
    y = np.array(labels)
    stratify = y if min(np.unique(y, return_counts=True)[1]) >= 2 and len(y) >= 10 else None
    if len(y) >= 10:
        test_size = max(round(len(y) * 0.25), len(np.unique(y))) if stratify is not None else 0.25
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42, stratify=stratify)
    else:
        X_tr, X_te, y_tr, y_te = X, X, y, y
    clf = LogisticRegression(max_iter=2000, C=4.0).fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    clf_full = LogisticRegression(max_iter=2000, C=4.0).fit(X, y)
    joblib.dump({"clf": clf_full, "labels": sorted(set(labels))}, _model_path(name))
    return {
        "model": name,
        "samples": len(texts),
        "labels": sorted(set(labels)),
        "accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "report": json.loads(json.dumps(classification_report(y_te, preds, output_dict=True, zero_division=0))),
        "train_seconds": round(time.perf_counter() - start, 2),
    }


def predict(name: str, texts: list[str]) -> list[dict]:
    path = _model_path(name)
    if not path.exists():
        raise FileNotFoundError(f"Model '{name}' has not been trained")
    bundle = joblib.load(path)
    clf = bundle["clf"]
    probs = clf.predict_proba(embed_texts(texts))
    out = []
    for t, p in zip(texts, probs):
        order = np.argsort(-p)
        out.append({"text": t, "label": clf.classes_[order[0]],
                    "scores": [{"label": clf.classes_[i], "score": round(float(p[i]), 4)} for i in order]})
    return out


def list_models() -> list[str]:
    d = _models_dir()
    return sorted(p.stem for p in d.glob("*.joblib")) if d.exists() else []
