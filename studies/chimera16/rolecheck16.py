"""Paired tests of incremental support roles, time order and readiness assignment."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import interval, weights


def main():
    dev = load_forecasts()[0]
    y = dev.win.to_numpy()
    w = weights(dev)
    rows = []
    table = pd.read_csv(OUT / "coverroles.csv")
    for split in ("teams", "maps"):
        base = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        p = {}
        for item in table[(table.split == split) & (table.pair == "actual")].itertuples():
            z = np.load(OUT / f"coverroles-{split}-{item.mode}-local.npz")["change"]
            p[item.mode] = np.clip(base + z.sum(1), 0, 1)
            np.testing.assert_allclose(w @ ((p[item.mode] - y) ** 2), item.brier, atol=1e-12, rtol=0)
            if item.mode == "support":
                np.testing.assert_allclose(
                    z, np.load(OUT / f"covervalue-{split}-support-local.npz")["change"], atol=1e-12
                )
        comparisons = [("support", k) for k in p if k.startswith("drop_") or k == "time_mean"]
        for a, b in comparisons + [("armed", "support"), ("armed", "shift")]:
            diff = abs(p[a] - p[b])
            loss = (p[b] - y) ** 2 - (p[a] - y) ** 2
            remaining = np.argsort(-diff)[10:]
            rows.append(
                dict(
                    split=split,
                    model=a,
                    control=b,
                    mean_shift=w @ diff,
                    remaining_gain=w[remaining] @ loss[remaining],
                    **interval(dev, w, loss),
                )
            )
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "rolecheck.csv", index=False)


if __name__ == "__main__":
    main()
