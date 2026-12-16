"""Compare models with separated and shared roster-change outputs."""

import numpy as np
from firstout15 import labels
from firsttrees15 import score
from revision15 import windows
from swing15 import DEST, load_forecasts


def models(suffix):
    pred = {}
    for key, name, mode in (
        ("joint", "firstout", "moving"),
        ("tree", "firstout", "routetree"),
        ("split", "firstsplit", "moving"),
        ("direct", "firstsplit", "direct"),
        ("side", "firstsplit", "side"),
    ):
        pred[key] = np.load(DEST / f"{name}{suffix}-local-{mode}.npy").astype(float)
    return pred, [(key, "split") for key in ("joint", "tree", "direct", "side")]


if __name__ == "__main__":
    from features14 import development

    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    prev, groups = windows(d, h)
    t, _ = labels(h, prev)
    score(dev, h, groups, t[: len(dev)], custom=models, report="firstsplit.csv")
