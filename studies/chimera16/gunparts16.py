"""Isolate assignment, hit rate and conditional pair changes for pooled damage."""

import numpy as np
import pandas as pd
from firstrike16 import I, J
from gunrace16 import outcomes
from gunvalue16 import values
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    full = outcomes(valid)
    w = weights(dev)
    win = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        pred = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        old = np.load(OUT / f"firepool-{split}-local.npz")["joint"][:, :50]
        probs = np.load(OUT / f"gunpool-{split}-local.npz")
        new = probs["hidden"][:, :50]
        peer = probs["peer"][:, :50]
        v = values(d, h, valid, full, split, n)
        q = np.load(OUT / f"gunrace-{split}-local.npz")["split"][:, :100].reshape(n, 50, 2)
        effect = (v * q / q.sum(2, keepdims=True).clip(min=1e-30)).sum(2) - pred[:, None]
        rate = old * new.sum(1, keepdims=True) / old.sum(1, keepdims=True).clip(min=1e-30)
        np.testing.assert_allclose(rate.sum(1), new.sum(1), atol=1e-7)

        def forecast(p, pred=pred, old=old, effect=effect):
            return np.clip(pred + ((p - old) * effect).sum(1), 0, 1)

        for name, p, ref in (("full", new, old), ("assignment", new, peer), ("rate", rate, old), ("pair", new, rate)):
            a = forecast(p)
            b = forecast(ref)
            diff = (b - win) ** 2 - (a - win) ** 2
            by = pd.Series(diff * w).groupby(dev.series.to_numpy()).sum()
            rows.append(
                dict(
                    split=split,
                    mode=name,
                    reference=w @ ((b - win) ** 2),
                    min_leave_one=min(
                        ((diff * w).sum() - by) / (1 - pd.Series(w).groupby(dev.series.to_numpy()).sum())
                    ),
                    **score(a, win, w),
                    **interval(dev, w, diff),
                )
            )
    df = pd.DataFrame(rows)
    print(df[["split", "mode", "gain", "lower", "upper", "improved", "min_leave_one"]].to_string(index=False))
    df.to_csv(OUT / "gunparts.csv", index=False)


if __name__ == "__main__":
    main()
