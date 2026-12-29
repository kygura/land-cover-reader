"""Train one model. Only the train and val splits are ever loaded here, never test.

python -m ml.train --run my_run --model mobilenet_v3_small --size 128
"""
import argparse
import json
import math
import time

import torch
from torch.nn import functional as F

from ml.data import ROOT, load, prepare
from ml.metrics import scores
from ml.model import LandCoverNet


def augment(x, colour):
    """Flips and quarter turns (land has no 'up'), plus optional colour shifts for haze, season and light."""
    if torch.rand(()) < .5: x = x.flip(-1)
    if torch.rand(()) < .5: x = x.flip(-2)
    x = torch.rot90(x, int(torch.randint(4, ())), (-2, -1))
    if colour:
        n = len(x); x = x.float()
        gain = 1 + colour * (torch.rand(n, 1, 1, 1) * 2 - 1)            # brighter or darker
        tint = 1 + colour / 2 * (torch.rand(n, 3, 1, 1) * 2 - 1)        # colour cast
        contrast = 1 + colour * (torch.rand(n, 1, 1, 1) * 2 - 1)
        mean = x.mean((2, 3), keepdim=True)
        x = (((x - mean) * contrast + mean) * gain * tint).clamp(0, 255)
    return x


@torch.no_grad()
def predict(model, x, size, bs=256, amp=False):
    model.eval(); out = []
    for i in range(0, len(x), bs):
        with torch.autocast("cpu", torch.bfloat16, enabled=amp):
            out.append(model(prepare(x[i:i + bs], size)).float())
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True); p.add_argument("--model", required=True)
    p.add_argument("--split", default="spatial"); p.add_argument("--size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=10); p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4); p.add_argument("--wd", type=float, default=0.02)
    p.add_argument("--colour", type=float, default=0.0); p.add_argument("--smooth", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--threads", type=int, default=4)
    a = p.parse_args(); torch.manual_seed(a.seed); torch.set_num_threads(a.threads)

    _, xt, yt = load("train", a.split); _, xv, yv = load("val", a.split)
    amp = a.model.startswith("resnet")  # bf16 is faster for resnet on this CPU, slower for mobilenet
    model = LandCoverNet(a.model).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW([{"params": model.features.parameters(), "lr": a.lr},
                             {"params": model.head.parameters(), "lr": a.lr * 4}], weight_decay=a.wd)
    steps = a.epochs * (len(xt) // a.bs); warm = steps // 20
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * .5 * (1 + math.cos(math.pi * s / steps)))
    (ROOT / "checkpoints").mkdir(exist_ok=True); history, best, t0 = [], None, time.time()
    for epoch in range(a.epochs):
        model.train(); total = 0.; order = torch.randperm(len(xt))
        for i in range(0, len(xt) - a.bs + 1, a.bs):
            j = order[i:i + a.bs]
            xb = prepare(augment(xt[j], a.colour), a.size).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cpu", torch.bfloat16, enabled=amp):
                logits = model(xb)
            loss = F.cross_entropy(logits.float(), yt[j], label_smoothing=a.smooth)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); total += loss.item()
        r = scores(yv, predict(model, xv, a.size, amp=amp).argmax(1))
        history.append(dict(epoch=epoch + 1, loss=total / (len(xt) // a.bs), minutes=(time.time() - t0) / 60,
                            **{k: r[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")}))
        print(a.run, {k: round(v, 4) for k, v in history[-1].items()}, flush=True)
        if best is None or r["balanced_accuracy"] > best["balanced_accuracy"]:
            best = dict(r, epoch=epoch + 1)
            torch.save(dict(model=a.model, size=a.size, state=model.state_dict()), ROOT / "checkpoints" / f"{a.run}.pt")
    (ROOT / "results" / "runs" / f"{a.run}.json").write_text(
        json.dumps(dict(run=a.run, args=vars(a), best=best, history=history), indent=1))


if __name__ == "__main__":
    main()
