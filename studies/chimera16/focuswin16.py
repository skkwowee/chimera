"""Nested action estimates at quiet players with a living teammate firing recently."""

import numpy as np
import pandas as pd
from focusspace16 import make
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit
from order16 import interval, weights
from peekstopwin16 import inputs
from quietfocus16 import axis
from quietrace16 import labels
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    r, j, v, z = make(d, h)
    y = labels(r, j)[0]["action"]
    x, pre = inputs(d, h)
    truth = d.win.to_numpy()
    w = weights(dev)

    def pool(a):
        a = np.asarray(a).reshape(len(r), -1)
        grid = np.zeros((len(d), 2, 5, a.shape[1]))
        grid[r, j // 5, j % 5] = a
        return np.c_[grid.sum(2).reshape(len(d), -1) / 5, grid.max(2).reshape(len(d), -1)]

    count = np.bincount(r, minlength=len(d))
    state = np.c_[x["stop"], pool(np.ones(len(r)))]
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    living = h[r[:, None], -1, mates, 5] > 0
    shots = np.load(OUT / "fireclock-local.npz")["counts"][r[:, None], -1, mates] > 0
    index, k = np.where(living & shots)
    alt = k.copy()
    for offset in (3, 2, 1):
        candidate = (k + offset) % 4
        alt = np.where(living[index, candidate], candidate, alt)
    slot = mates[index, k]
    current = h[r[index], -1, slot]
    focal = h[r[index], -1, j[index]]

    def origin(x):
        p = x[:, :3].astype(float)
        p[:, 2] += 64 - 18 * x[:, 11]
        return p

    p, b = origin(focal), origin(current)
    near = np.exp(-np.linalg.norm(p - b, axis=1) / 500)

    def summary(view):
        samples = b[:, None] + axis(view)[:, None] * np.arange(100, 2001, 50)[None, :, None]
        delta = samples - p[:, None]
        dist = np.linalg.norm(delta, axis=2)
        cosine = ((delta * axis(focal)[:, None]).sum(2) / dist.clip(min=1)).clip(-1, 1)
        legal = (dist >= 100) & (dist <= 2000)
        score = legal * np.exp(-np.rad2deg(np.arccos(cosine)) / 10)
        peak = score.max(1)
        out = np.zeros((len(r), 4))
        np.maximum.at(out, index, np.c_[peak, peak * near, score.mean(1), legal.mean(1)])
        return out

    np.testing.assert_allclose(summary(current), z["raw"], atol=1e-6)
    rotated = summary(h[r[index], -1, mates[index, alt]])
    previous = summary(h[r[index], -2, slot])
    raw = np.c_[state, pool(z["raw"])]
    controls = dict(
        rotated=np.c_[state, pool(rotated)],
        previous=np.c_[state, pool(previous)],
        range_only=np.c_[state, pool(z["raw"][:, 3])],
    )
    direct = np.c_[raw, pool(z["wall"])]
    rows = []
    for split in ("teams", "maps"):
        check = np.load(OUT / f"focusspace-{split}-local.npz")
        np.testing.assert_array_equal([r[r < n], j[r < n]], [check["r"], check["j"]])
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = tr[pre[tr]], te[pre[te]]
            if not len(b):
                continue
            i = np.flatnonzero(np.isin(r, tr))
            o = np.flatnonzero(np.isin(r, te))
            groups = pd.factorize(d.series.iloc[r[i]], sort=True)[0] % 3
            score = {k: np.zeros(len(r)) for k in ("raw", "both")}
            for train, test in [(i[groups != g], i[groups == g]) for g in range(3)] + [(i, o)]:
                assert not set(d.series.iloc[r[train]]) & set(d.series.iloc[r[test]])
                if len(test):
                    for k, p in score.items():
                        p[test] = fit(v[k], y, train, test)
            for k, p in score.items():
                np.testing.assert_allclose(p[o], check["action_" + k][o])
            variants = dict(
                **controls,
                state=state,
                raw=raw,
                direct=direct,
                compact=np.c_[state, pool(score["both"])],
                action=np.c_[direct, pool(score["both"])],
                plain=np.c_[direct, pool(score["raw"])],
            )
            for k, m in variants.items():
                model = LogisticRegression(C=0.1, max_iter=500).fit(m[a], truth[a])
                assert model.n_iter_.max() < 500
                dst = pred.setdefault(k, np.full(n, np.nan))
                assert np.isnan(dst[b]).all()
                dst[b] = model.predict_proba(m[b])[:, 1]
        assert all(np.array_equal(np.isfinite(p), pre[:n]) for p in pred.values())
        for key, ctrl in [
            ("raw", "state"),
            ("raw", "rotated"),
            ("raw", "previous"),
            ("raw", "range_only"),
            ("direct", "raw"),
            ("compact", "state"),
            ("action", "direct"),
            ("action", "plain"),
        ]:
            delta = np.where(pre[:n], (truth[:n] - pred[ctrl]) ** 2 - (truth[:n] - pred[key]) ** 2, 0)
            active = count[:n] > 0
            rows.append(
                dict(
                    split=split,
                    model=key,
                    control=ctrl,
                    windows=pre[:n].sum(),
                    active=(active & pre[:n]).sum(),
                    on=w @ (delta * active),
                    off=w @ (delta * ~active),
                    **interval(dev, w, delta),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "focuswin.csv", index=False)
    print(out.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
