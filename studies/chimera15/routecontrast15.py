"""Compare probability and log-odds corrections, with per-player pooling controls."""

import sys

import numpy as np
import pandas as pd
from candidate15 import construct
from checksubstitute15 import interval
from routeconfirm15 import MODES as REPEAT
from scipy.special import expit, logit
from sixscene15 import update
from substitute15 import MODES
from swing15 import DEST, load_forecasts, weights


def adjusted(a, p, live):
    def logits(v):
        return logit(v.clip(1e-6, 1 - 1e-6))

    l = logits(a)
    delta = (a[..., None] - p) * live
    diff = (l[..., None] - logits(p)) * live
    index = np.abs(delta).argmax(-1, keepdims=True)
    strongest = np.take_along_axis(delta, index, axis=2).squeeze(2)
    return {
        "intact": a,
        "probability": (a + 0.5 * delta.sum(-1)).clip(0, 1),
        "logodds": expit(l + 0.5 * diff.sum(-1)),
        "mean": (a + 0.5 * delta.sum(-1) / live.sum(-1)).clip(0, 1),
        "strongest": (a + 0.5 * strongest).clip(0, 1),
        "remaining": (a + 0.5 * (delta.sum(-1) - strongest)).clip(0, 1),
        "opposite": expit(l - 0.5 * diff.sum(-1)),
    }


def main(first):
    from features14 import development

    d, y, m = load_forecasts()
    _, h, _, _ = development()
    live = h[: len(d), -1, :, 5] > 0
    base = construct(m["candidate"])["both"]
    w = weights(d)
    rows = []
    for label, prefix, modes in [("initial", "substitute", MODES), ("fresh", "routeconfirm", REPEAT)]:
        if first and label == "fresh":
            continue
        a = np.load(DEST / f"{prefix}-partial.npy")[:, :, [0, 2]].sum(2)
        p = np.load(DEST / f"{prefix}-altered.npy", mmap_mode="r")[:, :, modes.index("routes"), :10].astype(float)
        pred = adjusted(a, p, live)
        for v in adjusted(a, np.broadcast_to(a[..., None], p.shape), live).values():
            np.testing.assert_allclose(v, a, atol=1.1e-6)
        loss = {name: ((update(base, q) - np.eye(5)[y]) ** 2).sum(1) for name, q in pred.items()}
        for key, new in loss.items():
            if key == "intact":
                continue
            rows.append(
                dict(
                    block=label,
                    recipe=key,
                    brier=w @ new,
                    over_probability=w @ (loss["probability"] - new),
                    **interval(d, w, loss["intact"] - new),
                )
            )
    df = pd.DataFrame(rows)
    print(df.round(7).to_string(index=False))
    if not first:
        df.to_csv(DEST / "routecontrast.csv", index=False)


if __name__ == "__main__":
    main("--first" in sys.argv)
