"""Spectator replay flags for predicted ray openings. Censor after selection."""

import numpy as np
import pandas as pd
from crocoiteeuclasezincitepool16 import DATA, OUT, RAY, SPLITS, load, table
from crocoitefeednet16 import degrees
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    with np.load(DATA) as f:
        q = dict(f)
    with np.load(RAY) as f:
        bank = dict(f)
    x = z["x"][s, 4]
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    a = degrees(x)[:, i, j]
    eligible = b["mask"] & ~q["static"] & (a <= 55) & (x[:, :, 14, None] <= 0)
    rows = []
    for k, h in enumerate((8, 16, 32)):
        label = q["truth"][:, :, :, k]
        mask = q["eligible"][:, :, :, k]
        for mode in ("instant", "forward"):
            candidate = eligible & bank[mode][:, :, :, k]
            best = np.where(candidate, a, 999).reshape(len(s), 50)
            ix = first(r, z["t"][s], candidate.any((1, 2)), -best.min(1))
            link = best[ix].argmin(1)
            who = link // 5
            other = 5 * (1 - who // 5) + link % 5
            key = ix, who, link % 5
            known = mask[key]
            hit = label[key] & known
            y = z["x"][s[ix], k + 5 if h < 32 else 8]
            facing = (degrees(y)[np.arange(len(ix)), who, other] <= 55) & (y[np.arange(len(ix)), who, 14] <= 0)
            code = q["static"].astype(int) + 2 * bank[mode][:, :, :, k]
            for split in SPLITS:
                p = table(b, split, code, mask, label, 4, np.array([0.01, 0.99, 0.01, 0.99]), 10)[key]
                rows.append(
                    dict(
                        split=split,
                        mode=mode,
                        ticks=h,
                        rounds=len(ids),
                        calls=len(ix),
                        censored=(~known).sum(),
                        mean=p[known].mean(),
                        hits=hit.sum(),
                        misses=(known & ~hit).sum(),
                        facing=(hit & facing).sum(),
                    )
                )
                if split == "strict" and h == 16 and mode == "instant":
                    for v in [np.flatnonzero(hit & facing)[0], np.flatnonzero(known & ~hit)[0]]:
                        print(ids[r[ix[v]]], z["t"][s[ix[v]]], who[v], other[v], p[v], hit[v])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezincitealerts.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
