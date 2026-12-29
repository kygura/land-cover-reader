"""Turn the replay's features into 3D positions, one layout per training moment (UMAP).

Photos the model finds alike land close together. Distances between far-apart groups mean little,
and so do the axes themselves. Needs umap-learn.
"""
import json
import warnings

import numpy as np

from ml.data import ROOT

warnings.filterwarnings("ignore")
OUT = ROOT / "web" / "scene"


def reduce(f):
    f = f / np.linalg.norm(f, axis=1, keepdims=True); f = f - f.mean(0)
    u, s, _ = np.linalg.svd(f, full_matrices=False)
    return u[:, :40] * s[:40]


def main():
    import umap
    z = np.load(ROOT / "checkpoints" / "replay.npz"); F, y = z["feats"].astype(np.float32), z["y"]
    n = len(F); out = [None] * n; init = "spectral"
    for k in range(n - 1, -1, -1):          # last to first, each started from the next, so photos move as little as possible
        e = umap.UMAP(n_components=3, n_neighbors=30, min_dist=.9, spread=1.6, init=init, random_state=0, n_epochs=250).fit_transform(reduce(F[k]))
        e = e - e.mean(0)
        if k == n - 1:
            e = e @ np.linalg.svd(e, full_matrices=False)[2].T        # widest direction first, for a wide screen
        else:
            u, _, v = np.linalg.svd(e.T @ out[k + 1]); e = e @ (u @ v)
        e = e / np.percentile(np.linalg.norm(e, axis=1), 95); out[k] = e; init = (e * 10).astype(np.float32); print("layout", k, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.round(np.clip(np.stack(out), -1.6, 1.6) / 1.6 * 32767).astype("<i2").tofile(OUT / "layout.bin")
    pred = z["logits"].argmax(2); pred.astype(np.uint8).tofile(OUT / "preds.bin")
    (OUT / "replay.json").write_text(json.dumps(dict(steps=z["steps"].tolist(), right=[int((p == y).sum()) for p in pred], label=y.tolist())))
    print([int((p == y).sum()) for p in pred])


if __name__ == "__main__":
    main()
