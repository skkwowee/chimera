"""Compare two observed trajectories within series and map. Restrict
to the first live landmark of each round and pair without replacement.
Survivor selection and unobserved intent prevent causal interpretation."""

import numpy as np
import pandas as pd
from crocoitebreakland16 import FILE, NAMES, OUT, at, degrees, development, sample
from scipy.spatial.distance import cdist


def main():
    z = sample()
    d = development()[0]
    with np.load(FILE) as f:
        s, p, v, y, pre, hit, shooter, path = [f[k] for k in ("s", "p", "v", "y", "pre", "hit", "shooter", "path")]
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    x = at(z, 0)[s]
    a = degrees(x)
    idx = np.arange(len(s))
    live = x[:, :, 5] > 0
    delta = x[:, :, :3] - at(z, -8)[s, :, :3]
    gap = np.linalg.norm(x[idx, v, :3] - x[idx, p, :3], axis=1)

    def state(k, l):
        team = (np.arange(10) // 5 == k[:, None] // 5) & live
        dist = np.linalg.norm(x[:, :, :3] - x[idx, k, None, :3], axis=2)
        return np.c_[
            team.sum(1),
            x[idx, k, 5] / 50,
            x[idx, k, 7] / 3000,
            np.exp(-a[idx, k, l] / 15),
            np.linalg.norm(delta[idx, k], axis=1) / 25,
            (team * x[:, :, 5]).sum(1) / 200,
            (team * x[:, :, 7]).sum(1) / 9000,
            (team * np.exp(-dist / 500)).sum(1),
            z["view"][s, 3, :, k].sum(1),
            x[idx, k, 14] > 0,
        ]

    features = np.c_[gap / 800, (z["t"][s] - z["start"][s]) / 2400, hit, state(v, p), state(p, v)]
    series = meta.series.to_numpy()
    side = v < 5
    r = z["r"][s]
    order = np.lexsort((s, z["t"][s], r))
    first = np.isin(s, s[order[np.unique(r[order], return_index=True)[1]]])
    blocked = path[:, 1] > 0
    early = path[:, 0] > 0
    held = ~blocked & ~early
    groups = meta.assign(side=side, role=shooter).groupby(["series", "map", "side", "role"]).indices
    outcomes = np.c_[y, y[:, 7] - y[:, 6]]
    names = NAMES + ["kill_minus_death"]
    rows = []
    for title, treat, control in (
        ("two", blocked & early, held),
        ("own", path[:, 4] > 0, held),
        ("observer", path[:, 5] > 0, held),
        ("timing", blocked & early, blocked & ~early),
        ("agency", path[:, 4] > 0, path[:, 5] > 0),
    ):
        for sample_name, mask in dict(first=first, all=s >= 0, damaged=pre | hit).items():
            pairs = []
            for ids in groups.values():
                l = ids[mask[ids] & treat[ids]]
                b = ids[mask[ids] & control[ids]]
                if not len(l) or not len(b):
                    continue
                dist = cdist(features[l], features[b])
                dist[r[l, None] == r[b]] = np.inf
                used = set()
                for flat in np.argsort(dist, axis=None):
                    i, j = np.unravel_index(flat, dist.shape)
                    if dist[i, j] > 2.25:
                        break
                    if r[l[i]] in used or r[b[j]] in used:
                        continue
                    used.update([r[l[i]], r[b[j]]])
                    pairs.append((l[i], b[j]))
            if not pairs:
                continue
            l, b = np.array(pairs).T
            for role, ok in dict(shooter=shooter[l], receiver=~shooter[l]).items():
                i, j = l[ok], b[ok]
                if len(i) < 10:
                    continue
                np.testing.assert_array_equal(series[i], series[j])
                ids, k = np.unique(series[i], return_inverse=True)
                draws = np.random.default_rng(615).multinomial(len(ids), np.ones(len(ids)) / len(ids), 2000)
                diff = outcomes[i] - outcomes[j]
                means = (
                    draws
                    @ np.stack([np.bincount(k, weights=col) for col in diff.T], 1)
                    / (draws @ np.bincount(k))[:, None]
                )
                lo, hi = np.quantile(means, [0.025, 0.975], axis=0)
                sd = features[np.r_[i, j]].std(0)
                balance = np.abs((features[i] - features[j]).mean(0)) / sd.clip(0.001)
                for w, name in enumerate(names):
                    rows.append(
                        dict(
                            design=title,
                            scope=sample_name,
                            role=role,
                            n=len(i),
                            series=len(ids),
                            max_smd=balance.max(),
                            endpoint=name,
                            one=outcomes[i, w].mean(),
                            two=outcomes[j, w].mean(),
                            difference=diff[:, w].mean(),
                            series_low=lo[w],
                            series_high=hi[w],
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitebreakmatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
