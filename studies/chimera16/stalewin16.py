"""Test alignment with a teammate-visible newer position versus own last sight.
Use one latest eligible update per directed pair within four seconds. All
geometry and yaw changes end by cutoff. Only preplant forecasts change.
"""

import numpy as np
import pandas as pd
from eventowner16 import designs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression


def wrap(v):
    return (v + 180) % 360 - 180


def updates(h):
    x = h[:, -9:]
    side = np.arange(10) // 5
    v = np.load(OUT / "pastview-local.npz")["possible"] & (side[:, None] != side)
    past = np.maximum.accumulate(np.where(v, np.arange(9)[None, :, None, None], -1), axis=1)
    ok = (past[:, 1:8] >= 0) & ~v[:, 1:8] & v[:, 1:8].any(2)[:, :, None, :] & (x[:, 2:9, :, 5, None] > 0)
    latest = np.where(ok, np.arange(1, 8)[None, :, None, None], 0).max(1)
    r, i, j = np.where(latest > 0)
    t = latest[r, i, j]
    old = past[r, t, i, j]
    assert (old < t).all() and (i // 5 != j // 5).all()

    def bearing(k):
        a = x[r, k, j, :2] - x[r, t, i, :2]
        return np.degrees(np.arctan2(a[:, 1], a[:, 0]))

    stale = bearing(old)
    actual = bearing(t)
    delta = wrap(actual - stale)
    yaw = x[r, t, i, 3]
    pre = x[r, t - 1, i, 3]
    post = x[r, t + 1, i, 3]

    def pref(target, angle):
        return (abs(wrap(angle - stale)) - abs(wrap(angle - target))).clip(-90, 90) / 90

    def contrast(target):
        now = pref(target, yaw)
        return now, now - pref(target, pre), pref(target, post) - now

    start, before, after = contrast(actual)
    alt, prior, wrong = contrast(stale - delta)
    hidden = ~v[r, t + 1, i, j]
    wide = abs(delta) >= 20
    sign = np.where(i < 5, 1, -1)

    def aggregate(*args):
        return np.column_stack([np.bincount(r, weights=sign * a, minlength=len(h)) for a in args])

    baseline = aggregate(
        np.ones(len(r)),
        (t - old) / 8,
        abs(delta) / 180,
        wide,
        hidden,
        start,
        alt,
        before,
        prior,
        abs(wrap(post - yaw)) / 180,
    )
    masks = dict(all=np.ones(len(r), bool), wide=wide, hidden=hidden, wide_hidden=wide & hidden)
    return baseline, {
        name: (aggregate(after * mask), aggregate(wrong * mask), np.bincount(r[mask], minlength=len(h)))
        for name, mask in masks.items()
    }


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    base, pre = designs(d, h)
    controls, signals = updates(h)
    context = np.c_[base["step"], controls]
    variants = {"context": context}
    for key, (a, b, _) in signals.items():
        variants[key] = np.c_[context, a]
        variants[key + "_mirror"] = np.c_[context, b]
    rows = []
    for split in ("teams", "maps"):
        pred = {}
        for name, z in variants.items():
            p = pred[name] = np.zeros(n)
            visits = np.zeros(n, int)
            for _, _, tr, te in folds(d, split == "maps"):
                tr = tr[pre[tr]]
                te = te[pre[te]]
                if not len(te):
                    continue
                visits[te] += 1
                assert not np.intersect1d(tr, te).size
                fit = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr])
                assert fit.n_iter_.max() < 400
                p[te] = fit.predict_proba(z[te])[:, 1]
            np.testing.assert_array_equal(visits, pre[:n])
        np.savez(OUT / f"stalewin-{split}-local.npz", **pred)
        for key, (_, _, count) in signals.items():
            active = (count[:n] > 0) & pre[:n]
            for ctrl in ("context", key + "_mirror"):
                gain = (pred[ctrl] - y[:n]) ** 2 - (pred[key] - y[:n]) ** 2
                assert not gain[~pre[:n]].any()
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        control=ctrl,
                        windows=active.sum(),
                        links=count[:n][active].sum(),
                        on=w @ (gain * active),
                        off=w @ (gain * ~active),
                        **interval(dev, w, gain),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "stalewin.csv", index=False)
    print(out.round(8).to_string(index=False))


if __name__ == "__main__":
    main()
