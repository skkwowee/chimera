"""Evaluate which opposing player receives elimination credit, conditional on an elimination."""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from tradehead16 import credited

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    live = h[:n, -1, :, 5] > 0
    labels = credited(live)
    truth = labels.clip(min=0)
    valid = labels >= 0
    eligible = valid.sum(1) >= 2
    ticks = np.load(OUT / "outcomes-local.npz")["damage"][:n]
    order = np.where((ticks > 0) & valid, ticks, 321)
    first = (order <= 320) & (order == order.min(1, keepdims=True))
    print(
        "Eligible, first includes credited, no live first",
        eligible.sum(),
        ((first * truth).sum(1) * eligible).sum(),
        (eligible & ~first.any(1)).sum(),
    )
    rows = []
    baseline = "--baseline" in sys.argv
    for split in ["teams", "maps"]:
        raw = np.load(OUT / f"trade-{split}-events.npz")["person"].astype(float)
        mass = raw[..., :10] * raw[..., 10:20] * valid
        proxy = (mass / mass.sum(2, keepdims=True).clip(min=1e-20)).mean(0)
        if baseline:
            p = proxy
        else:
            p = np.load(OUT / f"credit-{split}-events.npz")["person"][..., 36:].mean(0, dtype=float) * valid
        np.testing.assert_allclose(p.sum(1)[eligible], 1, atol=2e-6)
        controls = dict(uniform=valid / valid.sum(1, keepdims=True).clip(min=1))
        if not baseline:
            controls["proxy"] = proxy
        use = eligible.any(1)
        frame = dev[use]
        w = weights(frame)

        def metrics(q, use=use):
            top = q == q.max(1, keepdims=True)
            hit = (top * truth).sum(1) / top.sum(1)
            score = ((q - truth) ** 2).sum(1)
            return [(x * eligible).sum(1)[use] / eligible.sum(1)[use] for x in (hit, score)]

        hit, loss = metrics(p)
        for name, q in controls.items():
            prior_hit, prior = metrics(q)
            rows.append(
                dict(
                    split=split,
                    control=name,
                    windows=use.sum(),
                    events=eligible.sum(),
                    accuracy=w @ hit,
                    ref_accuracy=w @ prior_hit,
                    brier=w @ loss,
                    reference=w @ prior,
                    **interval(frame, w, prior - loss),
                )
            )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    print(report.to_string(index=False))
    if not baseline:
        report.to_csv(OUT / "creditchoice.csv", index=False)


if __name__ == "__main__":
    main()
