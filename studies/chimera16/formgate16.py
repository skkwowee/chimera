"""Estimate a formation effect for all quiet players, allowing different slopes by ally fire."""

import numpy as np
import pandas as pd
from formselect16 import candidates
from formwin16 import design
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from quietfocus16 import axis
from sklearn.linear_model import LogisticRegression


def geometry(h, r, j):
    a = r[:, None]
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    live = h[a, -1, mates, 5] > 0
    i, k = np.where(live)
    ally = h[r[i], -1, mates[i, k]]
    focal = h[r[i], -1, j[i]]
    delta = ally[:, :3].astype(float) - focal[:, :3]
    delta[:, 2] -= 18 * (ally[:, 11] - focal[:, 11])
    dist2 = (delta**2).sum(1)
    forward = (delta * axis(ally)).sum(1)
    fraction = np.zeros(len(i))
    for q in range(100, 2001, 50):
        sq = dist2 + q * q + 2 * q * forward
        fraction += (sq >= 100**2) & (sq <= 2000**2)
    return np.bincount(i, weights=fraction / 39, minlength=len(r)) / live.sum(1)


def signals(d, h):
    n = len(d)
    live = h[:, -1, :, 5] > 0
    shots = np.load(OUT / "fireclock-local.npz")["counts"][:, -2:] > 0

    def sides(z):
        return z.reshape(n, 2, 5).sum(2)

    now = sides(live & shots[:, -1]) > 0
    prior = sides(live & shots[:, -2]) > 0
    quiet = live & ~shots.any(1) & (h[:, -3, :, 5] == h[:, -1, :, 5]) & np.repeat(sides(live) > 1, 5, axis=1)
    r, j = np.where(quiet)
    covering = np.zeros_like(live, float)
    covering[r, j] = geometry(h, r, j)
    present = sides(quiet) > 0
    x = 2 * sides(covering) / sides(quiet).clip(min=1) - present

    def diff(z):
        return z[:, 0] - z[:, 1]

    fire = diff(x * now)
    none = diff(x * ~now)
    opts, count = candidates(d, h)
    np.testing.assert_allclose(fire, opts["uniform_smooth"][:, 0], atol=1e-12)
    np.testing.assert_array_equal(count, sides(quiet) * now)
    return dict(
        all=diff(x),
        fire=fire,
        no_fire=none,
        previous=diff(x * prior),
        opponent=diff(x * now[:, ::-1]),
        actual=opts["smooth"][:, 0],
        separate=np.c_[fire, none],
        by_side=np.c_[x * now, x * ~now],
        ct=-x[:, 1],
        t=x[:, 0],
    ), now


def evaluate(d, h, opts, context, pre, tag):
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy(float)
    w = weights(dev)
    rows = []
    estimates = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"].astype(float)
        adj = {k: np.zeros(n) for k in opts}
        seen = np.zeros(n, int)
        for fold, (_, _, tr, te) in enumerate(folds(d, split == "maps")):
            a, b = tr[pre[tr]], te[pre[te]]
            if not len(b):
                continue
            assert not set(d.series.iloc[a]) & set(d.series.iloc[b])
            g = pd.factorize(d.series.iloc[a], sort=True)[0] % 3
            p = np.full(len(a), np.nan)
            for i in range(3):
                u, v = a[g != i], a[g == i]
                assert not set(d.series.iloc[u]) & set(d.series.iloc[v])
                fit = LogisticRegression(C=0.1, max_iter=500).fit(context[u], y[u])
                assert fit.n_iter_.max() < 500
                p[g == i] = fit.predict_proba(context[v])[:, 1]
            seen[b] += 1
            wt = weights(d.iloc[a].reset_index(drop=True))
            for key, z in opts.items():
                x = z.reshape(len(d), -1)
                gram = (x[a].T * wt) @ x[a] + 0.01 * np.eye(x.shape[1])
                beta = np.linalg.solve(gram, x[a].T @ (wt * (y[a] - p))).clip(-0.05, 0.05)
                adj[key][b] = x[b] @ beta
                for col, value in enumerate(beta):
                    estimates.append(dict(split=split, fold=fold, model=key, col=col, value=value))
        np.testing.assert_array_equal(seen, pre[:n])
        if tag == "formgate":
            old = np.load(OUT / f"formselect-{split}-local.npz")
            np.testing.assert_allclose(adj["fire"], old["uniform_smooth"], atol=1e-7)
            np.testing.assert_allclose(adj["actual"], old["smooth"], atol=1e-7)
        np.savez(OUT / f"{tag}-{split}-local.npz", **adj)
        baseline = (y[:n] - ref) ** 2
        for key, z in adj.items():
            q = np.clip(ref + z, 0, 1)
            gain = baseline - (q - y[:n]) ** 2
            rows.append(
                dict(
                    split=split,
                    model=key,
                    n=(z != 0).sum(),
                    brier=w @ ((y[:n] - q) ** 2),
                    ece=score(q, y[:n], w)["ece"],
                    logloss=-w @ np.log(np.where(y[:n], q, 1 - q).clip(1e-7)),
                    **interval(dev, w, gain),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{tag}.csv", index=False)
    pd.DataFrame(estimates).to_csv(OUT / f"{tag}coef.csv", index=False)
    print(out.round(7).to_string(index=False))


if __name__ == "__main__":
    d, h, _, _ = development()
    x, pre, _ = design(d, h)
    opts, _ = signals(d, h)
    evaluate(d, h, opts, x["state"], pre, "formgate")
