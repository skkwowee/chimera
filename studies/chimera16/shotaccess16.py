"""Preplant round refit with shooter alignment to previously unobserved opponents.
All predictors end at the cutoff. Potential sight and past damage are proxies.
"""

import numpy as np
import pandas as pd
from eventowner16 import designs
from firstrike16 import angles
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = d.win.to_numpy()
    base, pre = designs(d, h)
    x = h[:, -1]
    live = x[:, :, 5] > 0
    side = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    seen = np.load(OUT / "pastview-local.npz")["possible"].any(1)
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -8:].any(1)
    known = seen | hit
    dist, aim = angles(x)
    near = np.exp(-dist / 1000)
    shots = np.load(OUT / "fireclock-local.npz")["counts"]
    recent = shots.any(1) & live
    peer = peer_index(live)

    def share(a):
        return np.repeat(a.reshape(len(d), 2, 5).sum(2) / live.reshape(len(d), 2, 5).sum(2), 5, axis=1)

    def diff(a):
        return a[:, :5].sum(1) - a[:, 5:].sum(1)

    def access(mask):
        return np.stack([(v * mask).max(2) for v in (near, aim, near * aim, near * aim.swapaxes(1, 2))], axis=2)

    fresh = access(valid & ~known)
    old = access(valid & known)

    def interaction(a, v):
        return diff((a - share(a))[:, :, None] * v)

    rotated = np.take_along_axis(recent, peer, axis=1)
    np.testing.assert_array_equal(share(recent), share(rotated))
    mainfx = np.c_[
        base["step"],
        diff(fresh) / 5,
        diff(old) / 5,
        diff(share(recent)[:, :, None] * fresh) / 5,
        diff(share(recent)[:, :, None] * old) / 5,
    ]
    new = interaction(recent, fresh)
    prior = interaction(recent, old)
    wrong = interaction(rotated, fresh)
    variants = dict(
        context=mainfx,
        fresh=np.c_[mainfx, new],
        prior=np.c_[mainfx, prior],
        rotated=np.c_[mainfx, wrong],
        both=np.c_[mainfx, prior, new],
        control=np.c_[mainfx, prior, wrong],
        near=np.c_[mainfx, new[:, 0]],
        aim=np.c_[mainfx, new[:, 1:]],
    )
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"eventowner-{split}-local.npz")
        pred = {"step": cache["step"][0]}
        for name, z in variants.items():
            p = pred[name] = np.zeros(n)
            visits = np.zeros(n, int)
            for _, _, tr, te in folds(d, split == "maps"):
                tr = tr[pre[tr]]
                te = te[pre[te]]
                if not len(te):
                    continue
                assert not np.intersect1d(tr, te).size
                visits[te] += 1
                fit = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr])
                assert fit.n_iter_.max() < 400
                p[te] = fit.predict_proba(z[te])[:, 1]
            np.testing.assert_array_equal(visits, pre[:n])
        np.savez(OUT / f"shotaccess-{split}-local.npz", **pred)
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        for ctrl in ("context", "prior", "rotated", "control", "step"):
            for name, p in pred.items():
                gain = (pred[ctrl] - y[:n]) ** 2 - (p - y[:n]) ** 2
                assert not gain[~pre[:n]].any()
                by = pd.Series(w * gain).groupby(dev.series.to_numpy()).sum()
                keep = ~dev.series.isin(by.nlargest(2).index).to_numpy()
                adj = np.clip(ref + 0.5 * (p - pred[ctrl]), 0, 1)
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        control=ctrl,
                        incumbent_gain=w @ ((ref - y[:n]) ** 2 - (adj - y[:n]) ** 2),
                        omit_two=np.average(gain[keep], weights=w[keep]),
                        **interval(dev, w, gain),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "shotaccess.csv", index=False)
    print(out[out.control == "context"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
