"""Do surviving opponents turn toward a shooter after a teammate is hit?"""

import numpy as np
import pandas as pd
from recoverfield16 import degrees
from scipy.spatial.distance import cdist
from worldrelaypeekorder16 import OUT, choice, inputs


def cohort():
    d, _, s, teams, pair, _, features, i, j = inputs()
    with np.load(OUT / "exactgrid-local.npz") as f:
        idx = pd.Index(f["r"]).get_indexer(d.key)
        assert (idx >= 0).all()
        np.testing.assert_array_equal(f["tick"][idx], d.tick)
        np.testing.assert_array_equal(f["offsets"][6:10], [0, 8, 16, 32])
        pre, x, mid, end = f["x"][idx][:, [4, 6, 8, 9]].transpose(1, 0, 2, 3)
        valid = f["remaining"][idx] > 32
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    shot = np.zeros((len(d), 10))
    last = np.zeros_like(shot)
    hurt = np.zeros((len(d), 10, 10), bool)
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, t, a, b, gun, kind, hp = log[lo:hi].T
        dt = t - row.tick
        ok = (dt > 0) & (dt <= 16) & (gun == 1) & (a >= 0) & (a < 10)
        fire = ok & (kind == 2)
        np.add.at(shot[u], a[fire], 1)
        np.maximum.at(last[u], a[fire], dt[fire])
        h = ok & (kind == 0) & (hp > 0) & (b >= 0) & (b < 10) & (a // 5 != b // 5)
        hurt[u, a[h], b[h]] = True
    r = np.arange(len(d))[:, None]
    theta = degrees(x)
    take = (
        valid[:, None]
        & (shot[r, j] > 0)
        & ~hurt[r, j, i]
        & (end[r, i, 5] > 0)
        & (mid[r, i, 5] > 0)
        & (theta[r, i, j] >= 10)
        & (pre[r, i, 5] > 0)
    )
    u, h = np.where(take)
    a, b = i[u, h], j[u, h]
    hit = hurt[u, b].any(1)

    def error(p):
        fixed = x.copy()
        fixed[:, :, 3:5] = p[:, :, 3:5]
        return degrees(fixed)[u, a, b]

    start = error(x)
    gain = error(mid) - error(end)
    y = (gain >= 10).astype(int)
    vis = features["access"][u, h, 7]
    dist = np.linalg.norm(x[u, a, :3] - x[u, b, :3], axis=1)
    speed = np.linalg.norm(x[u, a, :3] - pre[u, a, :3], axis=1)
    k = b == d.k.to_numpy()[u]
    z = np.column_stack(
        [start / 45, np.log1p(dist), speed / 30, (error(pre) - start) / 15, shot[u, b], last[u, b] / 8, vis, k, a < 5]
    )
    series = np.unique(s[u], return_inverse=True)[1]
    return d, teams, pair, series, u, a, b, z, hit, gain, y, start, error(mid), log, mid


def main():
    d, teams, pair, series, u, a, b, z, hit, gain, y, start, mid_error, _, _ = cohort()
    k = b == d.k.to_numpy()[u]
    vis = z[:, 6]
    rows = []

    def summary(name, p, q):
        std = np.sqrt((z[hit].var(0) + z[~hit].var(0)) / 2)
        smd = np.abs(z[p].mean(0) - z[q].mean(0)) / np.maximum(std, 1e-8)
        rows.append(
            dict(
                group=name,
                exposed=len(p),
                controls=len(q),
                exposed_turn=y[p].mean(),
                control_turn=y[q].mean(),
                exposed_gain=gain[p].mean(),
                control_gain=gain[q].mean(),
                max_smd=smd.max(),
                **dict(
                    zip(
                        ["angle", "range", "speed", "prior", "shots", "last", "visible", "opener", "side"],
                        smd,
                        strict=True,
                    )
                ),
            )
        )

    summary("all", np.where(hit)[0], np.where(~hit)[0])
    matches = []
    for ss in np.unique(series):
        p = np.where(hit & (series == ss))[0]
        q = np.where(~hit & (series == ss))[0]
        cost = cdist(z[p], z[q])
        cost[z[p, 4, None] != z[q, 4]] = np.inf
        cost[
            (u[p, None] == u[q])
            | (k[p, None] != k[q])
            | (vis[p, None] != vis[q])
            | (abs(start[p, None] - start[q]) > 20)
        ] = np.inf
        used = set()
        for ix in np.argsort(cost, axis=None):
            l, m = np.unravel_index(ix, cost.shape)
            if cost[l, m] > 1.6:
                break
            if p[l] not in used and q[m] not in used:
                matches.append((p[l], q[m]))
                used.update(matches[-1])
    p, q = np.array(matches).T
    summary("matched", p, q)
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "worldrelaypeekhurtturn16_counts.csv", index=False)
    draws = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))

    def interval(v, ids):
        weights = np.bincount(ids, minlength=series.max() + 1)[draws].sum(1)
        vals = np.bincount(ids, weights=v, minlength=series.max() + 1)[draws].sum(1)
        return np.quantile(vals[weights > 0] / weights[weights > 0], [0.025, 0.975])

    results = []
    lo, hi = interval(y[p] - y[q], series[p])
    results.append(dict(split="matched_rate", delta=(y[p] - y[q]).mean(), low=lo, high=hi))
    for name, fold in [("series", series % 5), ("map", d["map"].to_numpy()[u]), ("team", pair[u])]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            if name == "team":
                tr &= teams.map(set(teams.iloc[u[te]].explode()).isdisjoint).to_numpy()[u]
            masks.append((tr, te))

        def fit(extra, masks=masks):
            design = np.column_stack([np.ones(len(y)), z, extra, (start - mid_error) / 30, mid_error / 45])
            return choice(np.stack([design * 0, design], 1), y, np.ones(len(y)), masks)[:, 1]

        base = fit(hit * 0)
        pred = fit(hit)
        delta = (pred - y) ** 2 - (base - y) ** 2
        lo, hi = interval(delta, series)
        top = np.argsort(-pred)[:100]
        results.append(
            dict(
                split=name,
                n=len(y),
                events=y.sum(),
                baseline=np.mean((base - y) ** 2),
                brier=np.mean((pred - y) ** 2),
                delta=delta.mean(),
                low=lo,
                high=hi,
                correct100=y[top].sum(),
                mean100=pred[top].mean(),
            )
        )
    print(pd.DataFrame(results).to_string(index=False))
    pd.DataFrame(results).to_csv(OUT / "worldrelaypeekhurtturn16_scores.csv", index=False)


if __name__ == "__main__":
    main()
