"""Final test. The only file that loads a test split. Run once, after all choices are fixed.

python -m ml.evaluate --runs s2_small224_colour final_small224_colour_seed1 final_small224_colour_seed2 \
    --ship s2_small224_colour --cnn s1_small_cnn_64 --large s2_large224 --random random_small224_colour
"""
import argparse
import json

import numpy as np
import torch

from ml import baseline
from ml.calibration import fit_temperature, reliability
from ml.data import CLASSES, ROOT, load
from ml.metrics import scores
from ml.model import LandCoverNet
from ml.train import predict


def load_run(run):
    c = torch.load(ROOT / "checkpoints" / f"{run}.pt")
    m = LandCoverNet(c["model"]); m.load_state_dict(c["state"])
    return m.eval(), c["size"], c["model"]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; mid = p + z * z / (2 * n); w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((mid - w) / d), float((mid + w) / d)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True); p.add_argument("--ship", required=True)
    p.add_argument("--cnn", required=True); p.add_argument("--large", required=True); p.add_argument("--random", required=True)
    a = p.parse_args()
    assert not (ROOT / "results" / "test.json").exists(), "the final test has already been run"
    _, xv, yv = load("val"); names, xt, yt = load("test")
    out = {"classes": CLASSES, "test_images": len(yt), "shipped_run": a.ship}

    b = baseline.fit(); out["colour_baseline"] = scores(yt, b.predict(baseline.features(xt)))
    m, size, _ = load_run(a.cnn); out["small_cnn"] = scores(yt, predict(m, xt, size).argmax(1))
    m, size, _ = load_run(a.large); out["large"] = scores(yt, predict(m, xt, size).argmax(1))
    out["final_runs"] = {}
    for run in a.runs:
        m, size, name = load_run(run); lt = predict(m, xt, size)
        out["final_runs"][run] = scores(yt, lt.argmax(1))
        if run == a.ship:
            T = fit_temperature(predict(m, xv, size), yv); r = out["final_runs"][run]
            before, _ = reliability(lt, yt); after, bins = reliability(lt / T, yt)
            out["shipped"] = dict(model=name, size=size, temperature=T, ece_before=before, ece_after=after, reliability=bins,
                                  accuracy_95ci=wilson(int((lt.argmax(1) == yt).sum()), len(yt)), **r)
            torch.save(dict(names=names, logits=lt, y=yt), ROOT / "checkpoints" / "test_logits.pt")
    _, xr, yr = load("test", "random"); m, size, _ = load_run(a.random)
    out["random_split"] = scores(yr, predict(m, xr, size).argmax(1))
    (ROOT / "results" / "test.json").write_text(json.dumps(out, indent=1))
    f = lambda r: {k: round(r[k], 4) for k in ("accuracy", "balanced_accuracy", "macro_f1")}
    print("colour", f(out["colour_baseline"])); print("small cnn", f(out["small_cnn"])); print("large", f(out["large"]))
    for k, v in out["final_runs"].items(): print(k, f(v))
    print("random split", f(out["random_split"])); s = out["shipped"]
    print("T", s["temperature"], "ECE", s["ece_before"], "->", s["ece_after"], "CI", s["accuracy_95ci"])
    for c, r, q in zip(CLASSES, s["recall"], s["precision"]): print(f"{c:22s} recall {r:.3f} precision {q:.3f}")


if __name__ == "__main__":
    main()
