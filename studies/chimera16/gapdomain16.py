"""First eligible quiet observations across scored and extra development.

Use the gapcarry aim signal, including uniform share floor correction.
Raw T wins, not incumbent residuals. Whole-series bootstrap on the slope
per local SD. Within-map values subtract observed map means before sampling.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapcall16 import choose
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    live = h[:, -1, :, 5] > 0
    size = live.reshape(-1, 2, 5).sum(2)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    r = choose(rd, d.seconds.to_numpy(), (size >= 2).all(1) & ~fire[:, -1].any(1))
    assert (r < n).sum() == 772 and (r >= n).sum() == 1037
    x = h[r, -1]
    a = np.exp(-degrees(x) / 15)
    gap = np.linalg.norm(x[:, :5, None, :3] - x[:, None, 5:, :3], axis=3)
    p = (a[:, :5, 5:] + a[:, 5:, :5].transpose(0, 2, 1)) * np.exp(-gap / 800)
    p *= live[r, :5, None] & live[r, None, 5:]
    p = p.astype(float)
    p /= p.sum((1, 2), keepdims=True)
    sig = (p.sum(2) ** 2).sum(1) - (p.sum(1) ** 2).sum(1) - 1 / size[r, 0] + 1 / size[r, 1]
    f = d.iloc[r].copy()
    f["sig"] = sig
    f["full"] = (size[r] == 5).all(1)
    rows = []
    for name, mask in dict(scored=r < n, extra=r >= n).items():
        part = f[mask]
        for key, m in [("all", part), ("within_map", part), *part.groupby("map")]:
            v = m[["sig", "win"]].astype(float)
            if key == "within_map":
                v -= v.groupby(m["map"]).transform("mean")
            u, y = v.to_numpy().T
            g = pd.factorize(m.series)[0]
            k = g.max() + 1
            sums = np.zeros((k, 5))
            np.add.at(sums, g, np.c_[np.ones(len(g)), u, y, u * u, u * y])
            boot = np.random.default_rng(16).multinomial(k, np.ones(k) / k, size=5000)
            c, s, t, b, q = (boot @ sums).T
            slopes = (q - s * t / c) / np.sqrt(c * b - s * s)
            lo, hi = np.quantile(slopes, [0.025, 0.975]) if k >= 3 else (np.nan, np.nan)
            rows.append(
                dict(
                    pool=name,
                    map=key,
                    series=k,
                    demos=m.groupby(["series", "demo"]).ngroups,
                    rounds=len(m),
                    full=m.full.mean(),
                    mean_s=m.seconds.mean(),
                    median_s=m.seconds.median(),
                    p90_s=m.seconds.quantile(0.9),
                    min_s=m.seconds.min(),
                    at_min=(m.seconds == m.seconds.min()).mean(),
                    mean=m.sig.mean(),
                    sd=m.sig.std(ddof=0),
                    t_win=m.win.mean(),
                    corr=np.corrcoef(u, y)[0, 1],
                    slope=np.mean((u - u.mean()) * y) / u.std(),
                    low=lo,
                    high=hi,
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapdomain.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
