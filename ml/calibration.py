"""Temperature scaling: divide the scores by one number, fitted on validation images.

It never changes which class wins, only how confident the model says it is.
"""
import torch
from torch.nn import functional as F


def fit_temperature(logits, y):
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad(); loss = F.cross_entropy(logits / log_t.exp(), y); loss.backward(); return loss
    opt.step(closure)
    return float(log_t.exp())


def reliability(logits, y, bins=10):
    """Expected calibration error, and per confidence bin: how sure it said it was vs how often it was right."""
    conf, pred = logits.softmax(1).max(1)
    right = (pred == y).float(); ece, rows = 0., []
    for b in range(bins):
        m = (conf > b / bins) & (conf <= (b + 1) / bins)
        if m.any():
            c, r, n = float(conf[m].mean()), float(right[m].mean()), int(m.sum())
            ece += n / len(y) * abs(c - r); rows.append(dict(confidence=c, accuracy=r, n=n))
    return ece, rows
