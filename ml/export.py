"""Export the shipped model for the browser, plus everything the page shows.

The normalising and resizing are baked into the exported model, so the page feeds it raw pixels and
can't drift from what training did. Results come from results/test.json once the final test has been
run. Before that, the page gets validation results and labels itself a draft.

python -m ml.export --ship s2_small224_colour
"""
import argparse
import json

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from torch import nn

from ml.calibration import fit_temperature, reliability
from ml.data import CLASSES, IMAGES, ROOT, load, prepare
from ml.evaluate import load_run
from ml.metrics import scores

WEB = ROOT / "web"
COLS, THUMB = 75, 32       # thumbnails per row of the atlas, and their size in pixels
PACK = 75                  # original photos per file, so opening one photo fetches about 250 KB


class Browser(nn.Module):
    """raw 0-255 pixels (N,3,64,64) -> class scores, and each region's score for each class"""
    def __init__(self, net, size):
        super().__init__(); self.net, self.size = net, size

    def forward(self, pixels):
        return self.net.with_map(prepare(pixels, self.size))


def export_model(run, x):
    """Write model.onnx, then check it against PyTorch on every validation photo. Returns its scores."""
    net, size, _ = load_run(run); wrapped = Browser(net, size).eval(); path = WEB / "model.onnx"
    torch.onnx.export(wrapped, (x[:2].float(),), str(path), input_names=["pixels"], output_names=["scores", "map"],
                      dynamic_shapes={"pixels": {0: torch.export.Dim("batch", min=1, max=256)}}, dynamo=True, external_data=False)
    sess = ort.InferenceSession(str(path)); batches = [x[i:i + 128].float() for i in range(0, len(x), 128)]
    got = np.concatenate([sess.run(["scores"], {"pixels": b.numpy()})[0] for b in batches])
    with torch.no_grad(): want = torch.cat([wrapped(b)[0] for b in batches]).numpy()
    same = (got.argmax(1) == want.argmax(1)).mean()
    print(f"export: {path.stat().st_size / 1e6:.2f} MB, same answer as PyTorch on {same:.4%} of {len(x)} photos, largest score gap {np.abs(got - want).max():.5f}")
    assert same > 0.999
    return torch.from_numpy(got)


def export_photos(names, x):
    """One sheet of thumbnails for the 3D scene, and the original JPEGs packed 75 to a file."""
    out = WEB / "scene" / "photos"; out.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (COLS * THUMB, -(-len(x) // COLS) * THUMB))
    for i in range(len(x)):
        im = Image.fromarray(x[i].permute(1, 2, 0).numpy()).resize((THUMB, THUMB), Image.LANCZOS)
        sheet.paste(im, (i % COLS * THUMB, i // COLS * THUMB))
    sheet.save(WEB / "scene" / "atlas.jpg", quality=84)
    raw = [(IMAGES / n.rsplit("_", 1)[0] / n).read_bytes() for n in names]
    for k in range(0, len(raw), PACK):
        (out / f"{k // PACK}.bin").write_bytes(b"".join(raw[k:k + PACK]))
    (WEB / "scene" / "photos.json").write_text(json.dumps(dict(pack=PACK, bytes=[len(r) for r in raw])))


def results(ship, logits, y):
    """(what the page needs from the final test, or a clearly marked validation stand-in, and the temperature)"""
    keep = lambda r: {k: r[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")}
    test = ROOT / "results" / "test.json"
    if test.exists():
        t = json.loads(test.read_text()); assert t["shipped_run"] == ship; s = t["shipped"]
        return dict(phase="test", images=t["test_images"], shipped=s, random_split=keep(t["random_split"]),
                    compare={k: keep(t[k]) for k in ("colour_baseline", "small_cnn", "large")},
                    runs=[keep(r) for r in t["final_runs"].values()]), s["temperature"]
    best = lambda n: keep(json.loads((ROOT / "results" / "runs" / f"{n}.json").read_text())["best"])
    T = fit_temperature(logits, y); half = fit_temperature(logits[::2], y[::2])     # reliability is measured on the other half
    before, _ = reliability(logits[1::2], y[1::2]); after, bins = reliability(logits[1::2] / half, y[1::2])
    s = dict(temperature=T, ece_before=before, ece_after=after, reliability=bins, **scores(y, logits.argmax(1)))
    return dict(phase="validation", images=len(y), shipped=s,
                compare={k: best(n) for k, n in dict(colour_baseline="colour_baseline", small_cnn="s1_small_cnn_64", large="s2_large224").items()}), T


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ship", required=True); ship = p.parse_args().ship
    names, x, y = load("val")
    logits = export_model(ship, x); export_photos(names, x); page, _ = results(ship, logits, y)
    (WEB / "data.json").write_text(json.dumps(dict(classes=CLASSES, validation=float((logits.argmax(1) == y).float().mean()), **page)))
    s = page["shipped"]; print(page["phase"], "right", round(s["accuracy"] * page["images"]), "of", page["images"], "T", s["temperature"], "ECE", s["ece_before"], "->", s["ece_after"])


if __name__ == "__main__":
    main()
