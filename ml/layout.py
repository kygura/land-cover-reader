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


def turn(yaw, pitch):
    c, s, d, t = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T @ np.array([[1, 0, 0], [0, d, -t], [0, t, d]]).T


def pose(layouts, y, tries=500):
    """Choose the camera angle, since UMAP's axes are arbitrary, then centre every moment in the same frame.

    The angle is the one where the ten land types hide each other least in the finished layout, as the page sways.
    """
    from scipy.spatial import cKDTree
    from scipy.stats import special_ortho_group
    rng = np.random.RandomState(0); some = rng.choice(len(y), 1500, replace=False); e, t = layouts[-1][some], y[some]

    def clear(r):
        q = e @ r; total = 0
        for yaw in (-.42, 0, .42):
            v = (q @ turn(yaw, .16))[:, :2]; near = cKDTree(v).query(v, 16)[1][:, 1:]
            total += np.mean([(t[near[t == c]] == c).mean() for c in range(10)])
        w, h = np.ptp(np.percentile(q[:, :2], [1, 99], axis=0), axis=0)
        return total / 3 + .05 * min(w / h, 1.8)
    best = max(special_ortho_group.rvs(3, size=tries, random_state=0), key=clear); print("view score", round(clear(best), 3))
    out = []; size = None
    for k in range(len(layouts) - 1, -1, -1):
        q = layouts[k] @ best; lo, hi = np.percentile(q, [.3, 99.7], axis=0); q = q - (lo + hi) / 2; ext = (hi - lo) / 2
        if size is None: size = ext
        out.insert(0, q * min(1, *(size[:2] / ext[:2])))
    return np.stack(out)


def write(layouts):
    np.round(np.clip(layouts, -1.6, 1.6) / 1.6 * 32767).astype("<i2").tofile(OUT / "layout.bin")


def main():
    import umap
    z = np.load(ROOT / "checkpoints" / "replay.npz"); F, y = z["feats"].astype(np.float32), z["y"]
    n = len(F); out = [None] * n; init = "spectral"
    for k in range(n - 1, -1, -1):          # last to first, each started from the next, so photos move as little as possible
        e = umap.UMAP(n_components=3, n_neighbors=30, min_dist=.9, spread=1.6, init=init, random_state=0, n_epochs=250).fit_transform(reduce(F[k]))
        e = e - e.mean(0)
        if k < n - 1:
            u, _, v = np.linalg.svd(e.T @ out[k + 1]); e = e @ (u @ v)
        e = e / np.percentile(np.linalg.norm(e, axis=1), 95); out[k] = e; init = (e * 10).astype(np.float32); print("layout", k, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write(pose(np.stack(out), y))
    pred = z["logits"].argmax(2); pred.astype(np.uint8).tofile(OUT / "preds.bin")
    (OUT / "replay.json").write_text(json.dumps(dict(steps=z["steps"].tolist(), right=[int((p == y).sum()) for p in pred], label=y.tolist())))
    print([int((p == y).sum()) for p in pred])


if __name__ == "__main__":
    main()
