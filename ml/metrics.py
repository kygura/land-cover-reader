import numpy as np


def scores(y, pred, k=10):
    """Accuracy, balanced accuracy (average of the per-class recalls), macro F1, confusion matrix."""
    y, pred = np.asarray(y), np.asarray(pred)
    cm = np.zeros((k, k), int)
    np.add.at(cm, (y, pred), 1)
    tp, support, called = np.diag(cm), cm.sum(1), cm.sum(0)
    recall = tp / np.maximum(support, 1)
    precision = tp / np.maximum(called, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return dict(accuracy=float((y == pred).mean()), balanced_accuracy=float(recall.mean()), macro_f1=float(f1.mean()),
                recall=recall.tolist(), precision=precision.tolist(), confusion=cm.tolist())
