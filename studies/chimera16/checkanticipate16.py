"""Evaluate future interactions only for active players with a linked five-second visit."""

import sys

import numpy as np
import pandas as pd
from anticipate16 import outcomes
from history16 import OUT, development, load_forecasts
from social16 import peer_index

# isort: split
from firstweight15 import interval
from swing15 import weights

NAMES = ["outgoing", "incoming", "follow", "follow_target", "return", "shared"]


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    nxt, truth = outcomes(d, h)
    n = len(dev)
    y = truth[:n]
    use = nxt[:n] >= 0
    mask = y[..., 0] >= 0
    assert (mask[use].sum(1) > 0).all()
    assert np.array_equal(y >= 0, np.broadcast_to(mask[..., None], y.shape))
    assert (y[..., 2][mask] <= y[..., 0][mask]).all()
    assert (y[..., 3][mask] <= y[..., 1][mask]).all()
    assert (y[..., 4:][mask] <= y[..., 0:1][mask]).all()
    peer = peer_index(h[:n, -1, :, 5] > 0)
    conditional = "--conditional" in sys.argv
    profile = "conditional" if conditional else "anticipate"
    rows = []
    w = weights(dev[use])
    for split in ["teams", "maps"]:
        bank = np.load(OUT / f"{profile}-{split}-events.npz")
        p = bank["person"].mean(0, dtype=float)
        q = bank["peer"].mean(0, dtype=float)
        swap = p[np.arange(n)[:, None], peer]
        assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1

        def mean(x, mask=mask):
            return (x * mask[..., None]).sum(1)[use] / mask.sum(1)[use, None]

        observed = w @ mean(y)
        predicted = w @ mean(p)
        loss = mean((p - y) ** 2)
        controls = [("refit", q), ("frozen", swap)]
        if conditional:
            assert (p[..., 2:] <= p[..., [0, 1, 0, 0]]).all()
            direct = np.load(OUT / f"anticipate-{split}-events.npz")["person"].mean(0, dtype=float)
            controls.append(("direct", direct))
        for control, a in controls:
            prior = mean((a - y) ** 2)
            for k, name in enumerate(NAMES):
                rows.append(
                    dict(
                        split=split,
                        control=control,
                        event=name,
                        windows=use.sum(),
                        players=mask.sum(),
                        observed=observed[k],
                        predicted=predicted[k],
                        brier=w @ loss[:, k],
                        reference=w @ prior[:, k],
                        **interval(dev[use], w, prior[:, k] - loss[:, k]),
                    )
                )
        ix, slot = np.nonzero(h[:n, -1, :, 5] > 0)
        table = pd.DataFrame(p[ix, slot], columns=NAMES)
        table.insert(0, "slot", slot)
        table.insert(0, "window", ix)
        table.to_csv(OUT / f"{profile}-{split}-players-local.csv", index=False)
    report = pd.DataFrame(rows)
    assert len(report) == (36 if conditional else 24)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    report.to_csv(OUT / f"{profile}events.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
