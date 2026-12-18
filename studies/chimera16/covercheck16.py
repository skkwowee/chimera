"""Separate predictions for supported pairs from refit effects on other pairs."""

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights
from visionconvert16 import extra


def main():
    h = development()[1]
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = dev.win.to_numpy()
    support = extra(h)[1][:n].any(2)
    live = h[:n, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    rows = []
    for split in ("teams", "maps"):
        pred = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        changes = {
            k: np.load(OUT / f"covervalue-{split}-{k}-local.npz")["change"]
            for k in ("direct", "support", "rotated", "pooled")
        }
        c = changes["support"]
        assert np.max(abs(c[~valid])) < 1e-10
        changes.update(active=c * support, absent=c * ~support)
        np.testing.assert_allclose(c, changes["active"] + changes["absent"])
        for name, ref in (
            ("support", "direct"),
            ("support", "rotated"),
            ("support", "pooled"),
            ("active", "direct"),
            ("absent", "direct"),
        ):
            p, b = [np.clip(pred + changes[k].sum(1), 0, 1) for k in (name, ref)]
            gain = (b - y) ** 2 - (p - y) ** 2
            by = pd.Series(w * gain).groupby(dev["map"].to_numpy()).sum()
            rows.append(
                dict(
                    split=split,
                    mode=name,
                    control=ref,
                    windows=(abs(p - b) > 1e-8).sum(),
                    maps_better=(by > 0).sum(),
                    remaining_gain=by.sum() - by.max(),
                    **score(p, y, w),
                    **interval(dev, w, gain),
                )
            )
    t = pd.DataFrame(rows)
    print(
        t[
            [
                "split",
                "mode",
                "control",
                "windows",
                "maps_better",
                "remaining_gain",
                "brier",
                "gain",
                "lower",
                "upper",
                "improved",
            ]
        ].to_string(index=False)
    )
    t.to_csv(OUT / "covercheck.csv", index=False)


if __name__ == "__main__":
    main()
