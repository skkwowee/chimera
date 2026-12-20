"""Can allies alone flag a soon-to-be unsupported first firearm victim?
Scored dev only. Each quiet side with at least two alive is a separate
opportunity. Distances use XYZ, holding the cutoff roster fixed across time.
Score tied predictions fractionally. First-tick ties across pairs fail.
A reply means any OTHER ally inflicts firearm damage on the first shooter
in ticks +1..64 after impact. Short rounds stay, with no post-round reply.
No damage is a failure. Repeated windows and cutoff information proxies.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    h = development()[1][: len(dev)]
    alive = h[:, -1, :, 5] > 0
    prior = np.load(OUT / "fireclock-local.npz")["counts"][: len(dev), -1]
    r, s = np.where((alive.reshape(-1, 2, 5).sum(2) >= 2) & ~prior.reshape(-1, 2, 5).any(2))
    assert len(r) == 20319
    own = s[:, None] * 5 + np.arange(5)
    live = alive[r[:, None], own]
    pair = live[:, :, None] & live[:, None, :] & ~np.eye(5, dtype=bool)

    def nearest(t):
        xyz = h[r[:, None], t, own, :3]
        d = np.linalg.norm(xyz[:, :, None] - xyz[:, None], axis=-1)
        return np.where(live, np.where(pair, d, np.inf).min(2), 0)

    now, old, older = map(nearest, (-1, -2, -3))
    drift = now - old

    def vote(x):
        best = live & (x == np.where(live, x, -np.inf).max(1, keepdims=True))
        return best / best.sum(1, keepdims=True)

    weights = dict(
        chance=vote(np.zeros_like(now)),
        static=vote(now),
        drift=vote(drift),
        previous=vote(old - older),
        closing=vote(-drift),
        projected=vote(now + drift),
    )
    labels = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    limit = round_limits(dev)[r]
    assert (labels <= limit[:, None, None]).all()
    a = np.where(labels > 0, labels, 321).reshape(len(r), 100)
    t = a.min(1)
    src, victim = divmod(a.argmin(1), 10)
    unique = (t <= 192) & ((a == t[:, None]).sum(1) == 1)
    first = unique[:, None] & (own == victim[:, None])
    assert not (first & ~live).any()
    ret = labels[np.arange(len(r))[:, None], own, src[:, None]]
    reply = ((own != victim[:, None]) & (ret > t[:, None]) & (ret <= t[:, None] + 64)).any(1)
    target = first & ~reply[:, None]
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    series = dev.series.to_numpy()[r]
    rows = []
    for scope, m in dict(
        all=r >= 0,
        T=s == 0,
        CT=s == 1,
        three_plus=live.sum(1) >= 3,
        disjoint=~((weights["drift"] * weights["static"]) > 0).any(1),
        fast=drift.max(1) >= 75,
    ).items():
        for key, w in weights.items():
            v = (w * first).sum(1)
            hit = (w * target).sum(1)
            diff = hit - (weights["static"] * target).sum(1)
            by = pd.Series(diff[m]).groupby(series[m]).sum()
            rows.append(
                dict(
                    scope=scope,
                    rule=key,
                    calls=m.sum(),
                    ties=(w[m].max(1) < 1).sum(),
                    rounds=np.unique(rd[m]).size,
                    series=len(by),
                    targets=target[m].sum(),
                    first=v[m].sum(),
                    hits=hit[m].sum(),
                    rate=hit[m].mean(),
                    vs_static=diff[m].mean(),
                    better_series=(by > 0).sum(),
                    short_target=(target[m].any(1) & (limit[m] < t[m] + 64)).sum(),
                )
            )
    for lo, hi in [(0, 250), (250, 500), (500, 1000), (1000, np.inf)]:
        for key, q in dict(growing=drift >= 75, steady=abs(drift) < 75, closing=drift <= -75).items():
            m = live & (now >= lo) & (now < hi) & q
            ix = m.any(1)
            rows.append(
                dict(
                    scope=f"player_{lo}_{hi}",
                    rule=key,
                    calls=m.sum(),
                    rounds=np.unique(rd[ix]).size,
                    series=np.unique(series[ix]).size,
                    first=first[m].sum(),
                    hits=target[m].sum(),
                    rate=target[m].mean(),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "allydrift.csv", index=False)
    print(out[~out.scope.isin(["T", "CT", "three_plus"])].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
