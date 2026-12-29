"""Random 60/20/20 split, used only to measure how much a random split inflates the score."""
import random

from ml.data import ROOT, split_names

names = sorted(n for s in ("train", "val", "test") for n in split_names(s))
random.Random(0).shuffle(names)
for s, part in (("train", names[:16200]), ("val", names[16200:21600]), ("test", names[21600:])):
    (ROOT / "splits" / f"random-{s}.txt").write_text("\n".join(part) + "\n")
