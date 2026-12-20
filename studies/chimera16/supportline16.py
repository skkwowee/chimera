"""Stratify nearby injury reviews by static teammate sight and nav detour."""

import numpy as np
import pandas as pd
from coachbackup16 import signals
from history16 import OUT, development, load_forecasts


def barriers(r, i, j):
    rays = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[r, -1, i, j].any(1)
    path = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[r, -1, i, j]
    detour = (path[:, 2] > 0) & (path[:, 1] - path[:, 0] >= 250)
    return ~rays, detour


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, rules = signals(h)
    f = d.iloc[r][["series", "demo", "round", "seconds"]].reset_index(drop=True).assign(slot=i)
    ix = f[rules["injury"]].sort_values("seconds").drop_duplicates(["series", "demo", "round", "slot"]).index.to_numpy()
    r, i, j = r[ix], i[ix], j[ix]
    blocked, detour = barriers(r, i, j)
    dmg = np.load(OUT / "outcomes-local.npz")["damage"]
    t = np.where(dmg > 0, dmg, 999)
    own = np.minimum(t[r, i], t[r, :, i])
    other = np.minimum(t[r, j], t[r, :, j])
    lag = np.where(other <= 320, own, 999).min(1)
    assert (lag[r < n] <= 320).sum() == 115
    rows = []
    for split, subset in dict(scored=r < n, extra=r >= n).items():
        for scope, mask in dict(
            clear=~blocked,
            blocked=blocked,
            long=detour,
            short=~detour,
            both=blocked & detour,
            neither=~blocked & ~detour,
        ).items():
            a = lag[subset & mask]
            if len(a):
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        alerts=len(a),
                        shared=(a <= 320).sum(),
                        rate=(a <= 320).mean(),
                        lead_2s=((a >= 128) & (a <= 320)).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "supportline.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
