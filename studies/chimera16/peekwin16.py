"""Preplant spectator round forecasts with recent map exposure and action ownership."""

import numpy as np
import pandas as pd
from eventowner16 import designs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def features(d, h):
    z, pre = designs(d, h)
    cache = np.load(OUT / "mappast-local.npz")
    r, j, x = cache["r"], cache["j"], cache["x"]
    live = h[:, -1, :, 5] > 0
    np.testing.assert_array_equal([r, j], np.where(live))
    peer = peer_index(live)
    shot = np.load(OUT / "fireclock-local.npz")["counts"][:, -2:].any(1)
    step = np.load(OUT / "demosound-local.npz")["events"][:, -2:, :, 1, 0].any(1)
    hurt = h[:, -3, :, 5] > h[:, -1, :, 5]
    motion = np.linalg.norm(h[:, -1, :, :2] - h[:, -2, :, :2], axis=2) / 125
    who = np.stack([shot, step, hurt, motion, h[:, -1, :, 5] / 100], axis=2)

    def side(v):
        out = np.zeros((len(d), v.shape[1]))
        np.add.at(out, r, v * np.where(j[:, None] < 5, 1.0, -1.0))
        return out

    common = np.c_[z["step"], side(who[r, j]) / 5, side(x[:, 1:4]) / 64]
    recent = x[:, 4:7] / 8
    current = np.c_[common, side(recent)]

    def owner(k):
        return side(who[r, k] * recent[:, :1])

    return dict(
        context=common,
        recent=current,
        prior=np.c_[common, side(x[:, 10:13]) / 8],
        actual=np.c_[current, owner(j)],
        wrong=np.c_[current, owner(peer[r, j])],
    ), pre


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    variants, pre = features(d, h)
    y = d.win.to_numpy()
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        pred = {k: np.full(n, np.nan) for k in variants}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = tr[pre[tr]], te[pre[te]]
            if not len(b):
                continue
            assert not set(d.series.iloc[a]) & set(d.series.iloc[b])
            for key, v in variants.items():
                model = LogisticRegression(C=0.1, max_iter=500).fit(v[a], y[a])
                assert model.n_iter_.max() < 500
                pred[key][b] = model.predict_proba(v[b])[:, 1]
        assert all(np.array_equal(np.isfinite(v), pre[:n]) for v in pred.values())
        for key, ctrl in [("recent", "context"), ("recent", "prior"), ("actual", "recent"), ("actual", "wrong")]:
            delta = np.where(pre[:n], (y[:n] - pred[ctrl]) ** 2 - (y[:n] - pred[key]) ** 2, 0)
            rows.append(dict(split=split, model=key, control=ctrl, windows=pre[:n].sum(), **interval(dev, w, delta)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "peekwin.csv", index=False)
    print(out.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
