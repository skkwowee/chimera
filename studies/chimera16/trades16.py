"""Can a two-step forecast identify which teammate will eliminate the first killer?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def labels(live):
    arrays = np.load(OUT / "outcomes-local.npz")
    n = len(live)
    ticks, who = arrays["when"][:n], arrays["who"][:n]
    first = (ticks > 0) & (ticks == np.where(ticks > 0, ticks, 321).min(1, keepdims=True))
    i, j = np.nonzero(first)
    k = who[i, j]
    a = who[i, k.clip(min=0)]
    trade = (
        (k >= 0)
        & (k // 5 != j // 5)
        & (ticks[i, k.clip(min=0)] > ticks[i, j])
        & (a >= 0)
        & (a // 5 == j // 5)
        & (j != a)
    )
    i, j, k, a = [x[trade] for x in (i, j, k, a)]
    assert (ticks[i, k] > ticks[i, j]).all()
    return i, j, k, a


def normalize(x):
    return x / x.sum(1, keepdims=True).clip(min=1e-20)


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    live = h[:n, -1, :, 5] > 0
    i, j, k, a = labels(live)
    slots = np.arange(10)
    mask = live[i] & (slots // 5 == j[:, None] // 5) & (slots != j[:, None])
    use = (mask.sum(1) >= 2) & mask[np.arange(len(i)), a] & live[i, k]
    print("Trades, eligible", len(i), use.sum())
    i, j, k, a, mask = [x[use] for x in (i, j, k, a, mask)]
    frame = dev.iloc[i]
    w = weights(frame)
    rows = []
    for split in ("teams", "maps"):
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        # Approximate sender-specific elimination mass by first damage and severity.
        m = (raw[..., :10] * raw[..., 10:20]).mean(0)[i]
        m *= live[i, :, None] & live[i, None, :] & (slots[:, None] // 5 != slots // 5)
        idx = np.arange(len(i))
        attacker = normalize(m[idx, :, j])
        chain = normalize((m @ attacker[..., None]).squeeze(-1) * mask)
        known = normalize(m[idx, :, k] * mask)
        target = slots == a[:, None]

        def metrics(p, target=target):
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-8)
            top = p == p.max(1, keepdims=True)
            return ((p - target) ** 2).sum(1), (top * target).sum(1) / top.sum(1)

        loss, acc = metrics(chain)
        for name, q in dict(uniform=normalize(mask), outgoing=normalize(m.sum(2) * mask), known_attacker=known).items():
            prior, baseline = metrics(q)
            rows.append(
                dict(
                    split=split,
                    control=name,
                    events=len(i),
                    windows=len(np.unique(i)),
                    accuracy=w @ acc,
                    reference_accuracy=w @ baseline,
                    brier=w @ loss,
                    reference=w @ prior,
                    **interval(frame, w, prior - loss),
                )
            )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    report.to_csv(OUT / "trades.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
