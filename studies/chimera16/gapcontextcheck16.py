"""Verify shared and disjoint opponent pools and evaluate forecasts at
identical named pairs. Selector is the earlier two-stage policy.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapcontext16 import rivals
from history16 import OUT, load_forecasts


def check():
    rng = np.random.default_rng(16)
    mask = rng.random((40, 5, 5)) > 0.45
    e, i, j = np.where(mask)
    j = j + 5
    x = rng.random((len(e), 29)).astype(np.float32)
    local, other = rivals(x, e, i, j)
    v = x[:, [0, 5, 13, 14, 16, 23, 25, 26, 28]]
    for k in range(len(e)):
        touched = (i == i[k]) | (j == j[k])
        options = (e == e[k]) & (np.arange(len(e)) != k)
        for shared, actual in ((touched, local), (~touched, other)):
            np.testing.assert_array_equal(v[options & shared].max(0, initial=0), actual[k])


def main():
    check()
    d = load_forecasts()[0]
    rows = []
    for split in ("teams", "maps"):
        p = dict(np.load(OUT / f"gapcontext-{split}-local.npz"))
        z = np.load(OUT / f"gaptimely-{split}-local.npz")
        r, e, i, j = [z[k] for k in ("r", "e", "i", "j")]
        for k in ("factor", "forward"):
            np.testing.assert_array_equal(p[k], z[k])
        frame = d.iloc[r]
        rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        g = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        t = np.where(g > 0, g, 193)
        shot = np.load(OUT / "nextfire-local.npy")[r]
        wait = np.where(shot > 0, shot, 193).min(1)
        y = (np.minimum(t[e, i, j], t[e, j, i]) <= 192) & (wait[e] >= 32)
        start = np.r_[0, np.cumsum(np.bincount(e))[:-1]]
        idx = np.lexsort((j, i, -p["factor"], e))[start]
        calls = choose(rd, frame.seconds.to_numpy(), p["factor"][idx] >= 0.2)
        q = idx[calls]
        assert y[q].sum() == (115 if split == "maps" else 127)
        group = pd.factorize(frame.series.iloc[calls])[0]
        n = group.max() + 1
        w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        for key, a in p.items():
            err = (a[q] - y[q]) ** 2
            diff = (p["factor"][q] - y[q]) ** 2 - err
            gain = w @ np.bincount(group, diff) / (w @ np.bincount(group))
            rows.append(
                dict(
                    split=split,
                    model=key,
                    calls=len(q),
                    rate=y[q].mean(),
                    score=a[q].mean(),
                    brier=err.mean(),
                    gain=diff.mean(),
                    low=np.quantile(gain, 0.025),
                    high=np.quantile(gain, 0.975),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gapcontextcheck.csv", index=False)
    print(df.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
