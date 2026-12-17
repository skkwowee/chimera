"""Observed one-second return damage after historical cross-team hits."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    live = h[:n, -1, :, 5] > 0
    past = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n]
    future = np.load(OUT / "outcomes-local.npz")["damage"][:n]
    latest = np.where(past, np.arange(16)[None, :, None, None], -1).max(1)
    records = []
    for scope in ("window", "recipient"):
        limit = latest.max((1, 2) if scope == "window" else 1, keepdims=True)
        chosen = (latest == limit) & (limit >= 0)
        count = chosen.sum((1, 2) if scope == "window" else 1, keepdims=True)
        # Multiple possible senders or pairs in the newest 32 ticks are unordered.
        r, a, b = np.where(chosen & (count == 1))
        assert (a // 5 != b // 5).all()
        age = 15 - latest[r, a, b]
        valid = live[r] & (np.arange(10) // 5 != b[:, None] // 5)
        other = valid & (np.arange(10) != a[:, None])
        both = live[r, a] & live[r, b]
        hits = (future[r, b] > 0) & (future[r, b] <= 64)
        same = hits[np.arange(len(r)), a]
        diff = (hits & other).any(1)
        for lo, hi in ((0, 16), (0, 1), (1, 2), (2, 4), (4, 8), (8, 16)):
            selected = (age >= lo) & (age < hi)
            eligible = selected & both & other.any(1)
            assert eligible.any()
            records.append(
                dict(
                    scope=scope,
                    lag_min=lo / 2,
                    lag_max=hi / 2,
                    links=selected.sum(),
                    receiver_alive=live[r[selected], b[selected]].sum(),
                    both_alive=(selected & both).sum(),
                    choices=eligible.sum(),
                    windows=np.unique(r[eligible]).size,
                    series=dev.series.iloc[r[eligible]].nunique(),
                    same=same[eligible].sum(),
                    different=diff[eligible].sum(),
                    both_hit=(same & diff & eligible).sum(),
                    same_rate=same[eligible].mean(),
                    different_rate=diff[eligible].mean(),
                    mean_alternative_rate=((hits & other)[eligible].sum(1) / other[eligible].sum(1)).mean(),
                )
            )
    t = pd.DataFrame(records)
    print(t.round(4).to_string(index=False))
    t.to_csv(OUT / "replyclock.csv", index=False)


if __name__ == "__main__":
    main()
