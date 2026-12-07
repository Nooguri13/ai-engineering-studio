"""SHAP explanations for the Studio's classifiers: the text classifiers and the transaction anomaly detector."""
import json
import random
import threading
import uuid
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from shap.utils.transformers import SimpleTokenizer
from sklearn.preprocessing import StandardScaler

from app.ml import classifier
from app.providers.embeddings import embed_texts

SAMPLES = Path(__file__).resolve().parents[2] / "sample_data"
MAX_WORDS = 60
_lock = threading.Lock()


def _embed(texts: list[str]) -> np.ndarray:
    return embed_texts([t.strip() or "." for t in texts])  # masking every word leaves "", which some providers reject


@lru_cache(maxsize=1)
def _builtin():
    d = json.loads((SAMPLES / "support_tickets.json").read_text())
    return LogisticRegression(max_iter=2000, C=4.0).fit(_embed(d["texts"]), d["labels"])


def predictor(source: str, labels: list[str] | None = None):
    """(f, classes) where f maps a list of texts to class probabilities."""
    if source == "builtin":
        clf = _builtin()
        return (lambda xs: clf.predict_proba(_embed(list(xs)))), list(clf.classes_)
    if source == "zero-shot":
        labels = [x.strip() for x in labels or [] if x.strip()]
        if len(labels) < 2:
            raise ValueError("Zero-shot needs at least 2 labels")
        lab = _embed([f"This text is about {x}." for x in labels])

        def f(xs):
            s = _embed(list(xs)) @ lab.T * 20
            e = np.exp(s - s.max(1, keepdims=True))
            return e / e.sum(1, keepdims=True)
        return f, labels
    if source.startswith("model:"):
        path = classifier._model_path(source[6:])
        if not path.exists():
            raise ValueError(f"Classifier '{source[6:]}' has not been trained")
        clf = joblib.load(path)["clf"]
        return (lambda xs: clf.predict_proba(_embed(list(xs)))), list(clf.classes_)
    raise ValueError(f"Unknown classifier {source!r}")


class _Words(SimpleTokenizer):
    """Word tokens whose segments cover the whole string, so leading/trailing punctuation isn't dropped."""

    def __call__(self, s, return_offsets_mapping=True):
        out = super().__call__(s, return_offsets_mapping=True)
        offs = out["offset_mapping"]
        if offs:
            offs[0], offs[-1] = (0, offs[0][1]), (offs[-1][0], len(s))
            if len(offs) == 1:
                offs[0] = (0, len(s))
            out["input_ids"] = [s[a:b] for a, b in offs]
        return out


def _masked(tokens: list[str], drop: set[int], mask: str) -> str:
    return "".join(mask if i in drop else t for i, t in enumerate(tokens))


def explain_text(text: str, source: str, labels: list[str] | None = None, max_evals: int = 300, seed: int = 0) -> dict:
    clf, classes = predictor(source, labels)
    mask = f"MASK{uuid.uuid4().hex}"  # a sentinel that can't occur in the text

    def f(xs):  # masked words are deleted, not replaced
        return clf([" ".join(x.replace(mask, " ").split()) for x in xs])
    masker = shap.maskers.Text(_Words(), mask_token=mask, collapse_mask_token=True)
    tokens = list(masker.data_transform(text)[0])
    if not tokens:
        raise ValueError("Text has no words")
    if len(tokens) > MAX_WORDS:
        raise ValueError(f"Text has {len(tokens)} words; the limit is {MAX_WORDS}")
    with _lock:
        probs = f([text])[0]
        if len(tokens) == 1:  # one player: its Shapley value is simply f(text) - f(nothing)
            base = f([mask])[0]
            values = (probs - base)[None, :]
        else:
            sv = shap.Explainer(f, masker, output_names=classes, seed=seed)([text], max_evals=max_evals, batch_size=64)
            tokens, values, base = list(sv.data[0]), np.asarray(sv.values[0]), np.asarray(sv.base_values[0])
    c = int(np.argmax(probs))
    # Faithfulness: delete the k words SHAP credits most for the prediction, vs. k random words.
    order = [int(i) for i in np.argsort(-values[:, c]) if values[i, c] > 0 and tokens[i].strip()]
    rng = random.Random(seed)
    content = [i for i, t in enumerate(tokens) if t.strip()]
    deletion = []
    for k in range(1, min(3, len(content) - 1) + 1):
        top = f([_masked(tokens, set(order[:k]), mask)])[0][c] if len(order) >= k else None
        rand = f([_masked(tokens, set(rng.sample(content, k)), mask) for _ in range(8)])[:, c].mean()
        deletion.append({"k": k, "shap": None if top is None else round(float(top), 4), "random": round(float(rand), 4)})
    return {
        "classes": classes, "predicted": classes[c], "probs": [round(float(p), 4) for p in probs],
        "base": [round(float(b), 4) for b in base], "tokens": tokens,
        "values": values.round(4).tolist(), "additivity_gap": round(float(abs(base[c] + values[:, c].sum() - probs[c])), 4),
        "deletion": deletion,
    }


@lru_cache(maxsize=1)
def _tabular():
    df = pd.read_csv(SAMPLES / "transactions.csv")
    num = df.select_dtypes(include="number")
    X = StandardScaler().fit_transform(num)
    iso = IsolationForest(contamination=0.05, random_state=42, n_estimators=200).fit(X)
    # SHAP values explain the expected path length (higher = more normal); flip the sign so + means "more anomalous".
    sv = -shap.TreeExplainer(iso).shap_values(X)
    return df, list(num.columns), X, iso, sv


def explain_tabular(row: int | None = None) -> dict:
    df, cols, X, iso, sv = _tabular()
    flags = iso.predict(X) == -1
    scores = -iso.score_samples(X)
    z = np.abs(X)
    flagged = [int(i) for i in np.argsort(-scores) if flags[i]]
    rows = [{"index": i, "id": str(df.iloc[i, 0]), "score": round(float(scores[i]), 3),
             "z_top": cols[int(z[i].argmax())], "shap_top": cols[int(sv[i].argmax())]} for i in flagged]
    if row is None:
        row = flagged[0]
    if not 0 <= row < len(df):
        raise ValueError(f"Row must be between 0 and {len(df) - 1}")
    return {
        "features": cols, "rows": len(df), "flagged": rows,
        "agreement": round(sum(r["z_top"] == r["shap_top"] for r in rows) / max(len(rows), 1), 3),
        "importance": dict(zip(cols, np.abs(sv).mean(0).round(4).tolist())),
        "row": {"index": row, "values": {c: df.iloc[row][c].item() for c in df.columns if c in cols} |
                {c: str(df.iloc[row][c]) for c in df.columns if c not in cols},
                "z": dict(zip(cols, X[row].round(2).tolist())), "shap": dict(zip(cols, sv[row].round(4).tolist())),
                "anomaly": bool(flags[row]), "score": round(float(scores[row]), 3)},
        "means": {c: round(float(df[c].mean()), 2) for c in cols},
    }
