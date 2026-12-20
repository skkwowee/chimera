"""Preplant T-win test of fine movement and aim settling on the peekwin context.
Compare latest vs lagged half second. Hold both team totals and current
opening/shot context fixed when rotating movement over valid live teammates.
Paired gain uses the full development denominator, zero outside preplant.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from peekstop16 import features
from peekwin16 import features as context
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def inputs(d, h):
    z, pre = context(d, h)
    live = h[:, -1, :, 5] > 0
    r, j = np.where(live)
    cache = np.load(OUT / "mappast-local.npz")
    np.testing.assert_array_equal([r, j], [cache["r"], cache["j"]])
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    valid = live & (pose[:, -9:, :, 5] > 0).all(1)
    opened = np.zeros(live.shape)
    opened[r, j] = cache["x"][:, 4] / 8
    shot = np.load(OUT / "fireclock-local.npz")["counts"][:, -2:].any(1)
    ids = peer_index(valid)
    r, j = np.where(valid)
    motion = features(r, j)

    def side(x):
        return x[:, :5].sum(1) - x[:, 5:].sum(1)

    base = np.c_[z["recent"], side((live & ~valid).astype(float))]
    variants = dict(base=base)
    for key, values in motion.items():
        x = np.zeros((*live.shape, 8))
        x[r, j] = values / np.array([250, 250, 1, 15, 15, 250, 250, 1])
        wrong = x[np.arange(len(d))[:, None], ids]
        np.testing.assert_allclose(side(x), side(wrong), atol=1e-8)
        totals = np.c_[base, side(x) / 5]
        variants[key] = totals
        for name, m in [("owner", x), ("wrong", wrong)]:
            variants[f"{key}_{name}"] = np.c_[totals, side(m * opened[..., None]), side(m * shot[..., None])]
    return variants, pre


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    variants, pre = inputs(d, h)
    rows = []
    for split in ("teams", "maps"):
        pred = {key: np.full(n, np.nan) for key in variants}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = tr[pre[tr]], te[pre[te]]
            if not len(b):
                continue
            assert not set(d.series.iloc[a]) & set(d.series.iloc[b])
            for key, x in variants.items():
                fit = LogisticRegression(C=0.1, max_iter=500).fit(x[a], y[a])
                assert fit.n_iter_.max() < 500 and np.isnan(pred[key][b]).all()
                pred[key][b] = fit.predict_proba(x[b])[:, 1]
        assert all(np.array_equal(np.isfinite(p), pre[:n]) for p in pred.values())
        loss = {k: np.where(pre[:n], (p - y[:n]) ** 2, 0) for k, p in pred.items()}
        for key, ctrl in [
            ("stop", "base"),
            ("lag", "base"),
            ("stop", "lag"),
            ("stop_owner", "stop"),
            ("stop_owner", "stop_wrong"),
            ("stop_owner", "lag_owner"),
            ("lag_owner", "lag_wrong"),
            ("stop_owner", "base"),
        ]:
            rows.append(
                dict(
                    split=split,
                    model=key,
                    control=ctrl,
                    windows=pre[:n].sum(),
                    preplant_brier=(w @ loss[key]) / w[pre[:n]].sum(),
                    **interval(dev, w, loss[ctrl] - loss[key]),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "peekstopwin.csv", index=False)
    print(out.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
