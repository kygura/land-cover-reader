"""Re-run the shipped training recipe and save what the model makes of the validation photos along the way.

Feeds the page's opening scene. Uses train and val only. Same seed and same order as ml/train.py, so the
last snapshot should be the shipped checkpoint; the script checks that and says so.

python -m ml.replay --run s2_small224_colour
"""
import argparse
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from ml.data import ROOT, load, prepare
from ml.model import LandCoverNet
from ml.train import augment

EARLY = [0, 20, 50, 100, 180, 300, 506, 1012]


def main():
    p = argparse.ArgumentParser(); p.add_argument("--run", required=True); run = p.parse_args().run
    r = json.loads((ROOT / "results" / "runs" / f"{run}.json").read_text()); a = argparse.Namespace(**r["args"])
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    _, xt, yt = load("train"); _, xv, yv = load("val")
    model = LandCoverNet(a.model).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW([{"params": model.features.parameters(), "lr": a.lr},
                             {"params": model.head.parameters(), "lr": a.lr * 4}], weight_decay=a.wd)
    per = len(xt) // a.bs; steps = a.epochs * per; warm = steps // 20; last = r["best"]["epoch"] * per
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * .5 * (1 + math.cos(math.pi * s / steps)))
    want = EARLY + [last]; feats, logits, step = [], [], 0

    @torch.no_grad()
    def features(m):
        m.eval(); f = torch.cat([m.features(prepare(xv[i:i + 256], a.size)).mean((2, 3)) for i in range(0, len(xv), 256)])
        return f, m.head(f)

    def snapshot():
        f, l = features(model); feats.append(f.half().numpy()); logits.append(l.numpy()); model.train()
        print(step, int((l.argmax(1) == yv).sum()), "of", len(yv), flush=True)

    snapshot()
    for _ in range(r["best"]["epoch"]):
        order = torch.randperm(len(xt))
        for i in range(0, len(xt) - a.bs + 1, a.bs):
            j = order[i:i + a.bs]
            xb = prepare(augment(xt[j], a.colour), a.size).contiguous(memory_format=torch.channels_last)
            loss = F.cross_entropy(model(xb), yt[j], label_smoothing=a.smooth)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
            if step in want: snapshot()

    shipped = LandCoverNet(a.model); shipped.load_state_dict(torch.load(ROOT / "checkpoints" / f"{run}.pt")["state"])
    f, l = features(shipped); same = float((l.argmax(1).numpy() == logits[-1].argmax(1)).mean())
    print(f"replay's last snapshot gives the shipped model's answer on {same:.4%} of validation photos; "
          f"largest score gap {np.abs(l.numpy() - logits[-1]).max():.5f}")
    feats[-1], logits[-1] = f.half().numpy(), l.numpy()   # the last frame is the shipped checkpoint itself
    np.savez(ROOT / "checkpoints" / "replay.npz", feats=np.stack(feats), logits=np.stack(logits), y=yv.numpy(), steps=want, same=same)


if __name__ == "__main__":
    main()
