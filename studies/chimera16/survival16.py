"""Test whether predicted risk distinguishes surviving teammates before a death."""

import sys

import numpy as np
import pandas as pd
from edge16 import outcomes
from history16 import OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    profile = "marginal" if "--marginal" in sys.argv else "severity"
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    nxt, first = outcomes(d, h, first=True)
    valid = first[:n] >= 0
    active = valid.any(1)
    dead = h[nxt[:n].clip(min=0), -1, :, 5] <= 0
    same = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    pairs = (active & dead)[:, :, None] & (active & ~dead)[:, None, :] & same
    use = pairs.any((1, 2))
    frame = dev[use]
    w = weights(frame)

    def rank(p):
        delta = p[:, :, None] - p[:, None, :]
        score = (delta > 0) + 0.5 * (delta == 0)
        return (score * pairs).sum((1, 2))[use] / pairs.sum((1, 2))[use]

    rows = []
    for split in ("teams", "maps"):
        bank = np.load(OUT / f"{profile}-{split}-events.npz")
        scores = {}
        for k in bank.files:
            a = bank[k].astype(float)
            risk = (a[..., :10] * valid * a[..., 10:]).sum(2).mean(0) if profile == "severity" else a[..., 20].mean(0)
            scores[k] = rank(risk)
        scores["chance"] = np.full(use.sum(), 0.5)
        for control in ["chance", "peer", "event"]:
            rows.append(
                dict(
                    split=split,
                    control=control,
                    windows=use.sum(),
                    pairs=pairs.sum(),
                    accuracy=w @ scores["person"],
                    reference=w @ scores[control],
                    **interval(frame, w, scores["person"] - scores[control]),
                )
            )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.accuracy - report.reference, report.gain, atol=1e-10)
    report.to_csv(OUT / f"{profile}rank.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
