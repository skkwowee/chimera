"""Nested half-second action residuals as preplant winner features.
Partner order freezes at origin among live teammates. A missing eligible
partner contributes zero. No player prediction trained on its own series.
"""

import numpy as np
import pandas as pd
from eventowner16 import designs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from partnerpolicy16 import design
from sklearn.linear_model import LogisticRegression


def nuisance(x, y, r, tr, te, groups):
    train = np.isin(r, tr)
    test = np.isin(r, te)
    assert not (train & test).any()
    p = np.zeros(len(r))
    reg = 20 * np.eye(x.shape[1])
    reg[0, 0] = 0
    g = groups[r]
    blocks = []
    for k in range(3):
        mask = train & (g == k)
        a = x[mask]
        blocks.append((a.T @ a, a.T @ y[mask]))
    for k in range(4):
        use = [v for j, v in enumerate(blocks) if j != k]
        a, b = map(sum, zip(*use, strict=True))
        ix = test if k == 3 else train & (g == k)
        p[ix] = np.clip(x[ix] @ np.linalg.solve(a + reg, b), 0, 1)
    return p, test


def stats(active, label, p, order):
    def diff(v):
        return v[:, :5].sum(1).astype(float) - v[:, 5:].sum(1)

    def pair(v, k):
        return diff(v * np.take_along_axis(v, order[:, :, k], axis=1))

    def allpairs(v):
        return diff(v * (v.reshape(len(v), 2, 5).sum(2).repeat(5, axis=1) - v)) / 4

    e = label - p
    common = np.c_[diff(active) / 5, diff(label), diff(p), allpairs(active), allpairs(label), allpairs(p), allpairs(e)]
    for k in (0, 1):
        common = np.c_[common, pair(active, k) / 5, pair(label, k), pair(p, k)]
    return common, pair(e, 0), pair(e, 1)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = d.win.to_numpy()
    z, pre = designs(d, h)
    base = z["step"]
    r, i, x, tasks, _ = design(d, h)
    a = h[:, -2]
    live = a[:, :, 5] > 0
    side = np.arange(10) // 5
    valid = live[:, None, :] & (side[:, None] == side) & ~np.eye(10, dtype=bool)
    dist = np.linalg.norm(a[:, :, None, :3] - a[:, None, :, :3], axis=3)
    order = np.where(valid, dist, np.inf).argsort(2)[:, :, :2]
    groups = pd.factorize(d.series, sort=True)[0] % 3
    data = {}
    for task, (mask, label) in tasks.items():
        rr, ii = r[mask], i[mask]
        act = np.zeros(live.shape, float)
        obs = act.copy()
        act[rr, ii] = 1
        obs[rr, ii] = label[mask]
        data[task] = rr, ii, act, obs, x["team"][mask].astype(float), label[mask].astype(float)
    rows = []
    for split in ("teams", "maps"):
        check = {task: np.load(OUT / f"partnerpolicy-{task}-{split}-local.npz")["team"] for task in tasks}
        pred = {}
        visits = np.zeros(n, int)
        for _, _, tr, te in folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            parts = []
            for task, (rr, ii, act, obs, xx, yy) in data.items():
                pp, test = nuisance(xx, yy, rr, tr, te, groups)
                np.testing.assert_allclose(pp[test], check[task][np.flatnonzero(test)], atol=1e-8, rtol=0)
                p = np.zeros(live.shape)
                p[rr, ii] = pp
                parts.append(stats(act, obs, p, order))
            tr = tr[pre[tr]]
            te = te[pre[te]]
            if not len(te):
                continue
            visits[te] += 1
            (u, f, g), (v, b, c) = parts
            common = np.c_[base, u, v]
            for key, mat in dict(
                context=common,
                fire=np.c_[common, f],
                brake=np.c_[common, b],
                nearest=np.c_[common, f, b],
                second=np.c_[common, g, c],
                both=np.c_[common, f, b, g, c],
            ).items():
                fit = LogisticRegression(C=0.1, max_iter=400).fit(mat[tr], y[tr])
                assert fit.n_iter_.max() < 400
                pred.setdefault(key, np.zeros(n))[te] = fit.predict_proba(mat[te])[:, 1]
        np.testing.assert_array_equal(visits, pre[:n])
        pred["base"] = np.load(OUT / f"eventowner-{split}-local.npz")["step"][0]
        np.savez(OUT / f"partnersync-{split}-local.npz", **pred)
        for name, p in pred.items():
            for ref in ("base", "context", "second"):
                if name == ref:
                    continue
                gain = (pred[ref] - y[:n]) ** 2 - (p - y[:n]) ** 2
                assert not gain[~pre[:n]].any()
                by = pd.Series(w * gain).groupby(dev.series.to_numpy()).sum()
                keep = ~dev.series.isin(by.nlargest(2).index).to_numpy()
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        ref=ref,
                        omit_two=np.average(gain[keep], weights=w[keep]),
                        **interval(dev, w, gain),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "partnersync.csv", index=False)
    print(out[out.ref == "context"].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
