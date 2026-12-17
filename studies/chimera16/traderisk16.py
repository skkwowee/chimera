"""Forecast a trade anywhere after the first elimination inside the next five seconds."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from trades16 import labels

# isort: split
from firstweight15 import interval
from swing15 import weights


def estimate(raw, live, control):
    slot = np.arange(10)
    valid = live[:, :, None] & live[:, None, :] & (slot[:, None] // 5 != slot // 5)
    m = raw[..., :10] * raw[..., 10:20] * valid
    # For each possible victim, approximate the distribution of their attacker.
    attacker = m / m.sum(1, keepdims=True).clip(min=1e-20)
    if control == "uniform":
        attacker = valid / valid.sum(1, keepdims=True).clip(min=1)
    if control == "independent":
        out = m.sum(2, keepdims=True) * valid
        attacker = out / out.sum(1, keepdims=True).clip(min=1e-20)
    # Exclude each victim's own contribution to the attacker's elimination risk.
    answer = m.sum(1)[:, None, :] - m
    conditional = (attacker.transpose(0, 2, 1) * answer).sum(2)
    risk = raw[..., 21] * live * conditional
    assert risk.min() >= -1e-9 and risk.sum(1).max() <= 1.00001
    return risk


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    live = h[:n, -1, :, 5] > 0
    i, j, _, _ = labels(live)
    target = np.zeros((n, 10))
    target[i, j] = 1
    assert target.sum(1).max() == 1
    w = weights(dev)
    rows = []
    for split in ["teams", "maps"]:
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        pred = {k: np.mean([estimate(a, live, k) for a in raw], 0) for k in ["person", "uniform", "independent"]}
        for task in ("any", "victim"):

            def loss(x, task=task):
                residual = x - target
                return residual.sum(1) ** 2 + ((residual**2).sum(1) if task == "victim" else 0)

            p = pred["person"]
            for key in ["uniform", "independent"]:
                q = pred[key]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=key,
                        windows=n,
                        events=len(i),
                        observed=w @ target.sum(1),
                        predicted=w @ p.sum(1),
                        ref_predicted=w @ q.sum(1),
                        brier=w @ loss(p),
                        reference=w @ loss(q),
                        **interval(dev, w, loss(q) - loss(p)),
                    )
                )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    report.to_csv(OUT / "traderisk.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
