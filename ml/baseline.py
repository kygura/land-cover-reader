"""Baseline: logistic regression on 24 colour statistics per image. No shapes, no texture layout."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.data import ROOT, load
from ml.metrics import scores


def features(x):
    v = x.numpy().astype(np.float32).reshape(len(x), 3, -1) / 255
    q = np.percentile(v, [5, 25, 50, 75, 95], axis=2).transpose(1, 2, 0).reshape(len(x), -1)
    pairs = [(0, 1), (0, 2), (1, 2)]
    c = v - v.mean(2, keepdims=True)
    cov = np.stack([(c[:, a] * c[:, b]).mean(1) for a, b in pairs], 1)
    return np.concatenate([v.mean(2), v.std(2), q, cov], 1)


def fit(kind="spatial"):
    _, x, y = load("train", kind)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(features(x), y.numpy())


if __name__ == "__main__":
    m = fit()
    _, x, y = load("val")
    r = scores(y, m.predict(features(x)))
    (ROOT / "results" / "runs" / "colour_baseline.json").write_text(json.dumps({"run": "colour_baseline", "best": r}, indent=1))
    print("colour baseline, val:", {k: round(r[k], 4) for k in ("accuracy", "balanced_accuracy", "macro_f1")})
