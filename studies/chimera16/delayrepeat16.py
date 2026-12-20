"""Audit changes from using every firearm event instead of the first per edge."""

import numpy as np
import pandas as pd
from history16 import OUT


def main():
    z = np.load(OUT / "delayreply-local.npy")
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    data = np.load(OUT / "delayrisk-maps-local.npz")
    r, j = data["r"], data["j"]
    use = z[r, j, 2] == 1
    r, j = r[use], j[use]
    t, src, _, own, ally, _ = z[r, j].T
    np.testing.assert_array_equal(t, gun[r, src, j, 0])
    peer = (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    rev = gun[r, :, src, 0]
    rows = []
    for lag in (64, 128):
        after = (rev > t[:, None]) & (rev <= t[:, None] + lag)
        selfhit = after[np.arange(len(r)), j]
        helped = (after & peer).any(1)
        a = (own > 0) & (own <= lag)
        b = (ally > 0) & (ally <= lag)
        for key, before, exact in [("self", selfhit, a), ("ally", helped, b), ("either", selfhit | helped, a | b)]:
            assert not (before & ~exact).any()
            rows.append(
                dict(
                    ticks=lag,
                    role=key,
                    n=len(r),
                    first_only=before.sum(),
                    all_events=exact.sum(),
                    recovered=(exact & ~before).sum(),
                )
            )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "delayrepeat.csv", index=False)


if __name__ == "__main__":
    main()
