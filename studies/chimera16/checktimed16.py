"""Audit joint first-elimination timing against forecasts with identical marginals."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from severity16 import outcomes, race_targets

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    nxt, first = outcomes(d, h, first=True)
    active = (first >= 0).any(1)
    target = race_targets(h, nxt, active, d.win.to_numpy(), True)[:n, :, 4:].clip(min=0)
    use = nxt[:n] >= 0
    w = weights(dev[use])
    rows = []
    for split in ["teams", "maps"]:
        bank = np.load(OUT / f"timed-{split}-events.npz")["person"].mean(0, dtype=float)
        alive = h[:n, -1, :, 5] > 0
        p = bank[..., 25:] * alive[..., None]
        recipient = p.sum(2, keepdims=True)
        np.testing.assert_allclose(recipient[..., 0], bank[..., 21] * alive, atol=2e-6)
        total = p.sum((1, 2), keepdims=True)
        np.testing.assert_allclose(total.ravel() + bank[:, 0, 22], 1, atol=1e-5)
        independent = recipient * p.sum(1, keepdims=True) / total.clip(min=1e-10)
        for axis in (1, 2):
            np.testing.assert_allclose(independent.sum(axis), p.sum(axis), atol=1e-9)
        prior = np.load(OUT / f"ending-{split}-events.npz")["person"][..., 21].mean(0, dtype=float) * alive
        for key, a, b, y in [
            ("independent", p, independent, target),
            ("uniform", p, np.broadcast_to(recipient / 10, p.shape), target),
            ("player", recipient, prior[..., None], target.sum(2, keepdims=True)),
        ]:

            def loss(q, y=y):
                return (((q - y) ** 2).sum((1, 2)) + (q.sum((1, 2)) - y.sum((1, 2))) ** 2)[use]

            new = loss(a)
            old = loss(b)
            rows.append(
                dict(
                    split=split,
                    control=key,
                    windows=use.sum(),
                    brier=w @ new,
                    reference=w @ old,
                    **interval(dev[use], w, old - new),
                )
            )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    report.to_csv(OUT / "timedaudit.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
