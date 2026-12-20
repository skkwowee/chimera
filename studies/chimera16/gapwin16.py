"""Nested development transfer of first firearm damage probabilities.
Outer team/map splits for both tasks. Inside outer training, hold out
whole series for every intermediate prediction consumed by the winner fit.
"""

import numpy as np
import pandas as pd
from formdefense16 import design_blocks
from gaprace16 import design, fit
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


def risks(x, series, target, train, test):
    z = np.full((len(series), 2), np.nan)

    def forecast(a, b):
        assert not set(series[a]) & set(series[b])
        assert np.isnan(z[b]).all()
        if b.any():
            z[b] = fit(x, target.ravel(), a.repeat(2), b.repeat(2)).reshape(-1, 2)

    ix = np.flatnonzero(train)
    for _, b in GroupKFold(3).split(ix, groups=series[ix]):
        dest = np.zeros(len(series), bool)
        dest[ix[b]] = True
        forecast(train & ~dest, dest)
    forecast(train, test)
    assert np.array_equal(np.isfinite(z).all(1), train | test)
    return z


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    r, x, tick = design(h)
    target = tick < tick[:, ::-1]
    base, pre, _, _ = design_blocks(d, h)
    eligible = np.zeros(len(d), bool)
    eligible[r] = True
    context = np.c_[base["full"], eligible]

    # Same two signed summaries for every version. A sum is a score for
    # contact, since binary side forecasts can add to more than one.
    def pack(v):
        z = np.zeros((len(d), 2))
        z[r, 0] = v.sum(1)
        z[r, 1] = v[:, 0] - v[:, 1]
        return z

    # Feed the actual projected ray features for both sides directly.
    size = x["forward"].shape[1] // 2
    offset = x["state"].shape[1] // 2
    block = x["forward"][:, 1 + offset : 1 + size]
    raw = np.zeros((len(d), 2 * block.shape[1]))
    raw[r] = block.reshape(len(r), -1)
    records = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"gaprace-{split}-local.npz")
        assert np.array_equal(cache["r"], r[r < n])
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        pred = {
            k: np.full(n, np.nan)
            for k in ("context", "state", "reverse", "forward", "direction", "contact", "raw", "both")
        }
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = tr[pre[tr]], te[pre[te]]
            if not len(b):
                continue
            assert not set(d.series.iloc[a]) & set(d.series.iloc[b])
            test = np.isin(r, te)
            models = dict(context=context, raw=np.c_[context, raw])
            for key in ("state", "reverse", "forward"):
                z = risks(x[key], d.series.to_numpy()[r], target, np.isin(r, tr), test)
                np.testing.assert_allclose(z[test], cache[key][test[r < n]], atol=1e-7)
                models[key] = np.c_[context, pack(z)]
            models["direction"] = np.c_[context, pack(z)[:, 1]]
            models["contact"] = np.c_[context, pack(z)[:, 0]]
            models["both"] = np.c_[context, raw, pack(z)]
            for key, v in models.items():
                m = LogisticRegression(C=0.1, max_iter=500).fit(v[a], y[a])
                assert m.n_iter_.max() < 500 and np.isnan(pred[key][b]).all()
                pred[key][b] = m.predict_proba(v[b])[:, 1]
        assert all(np.array_equal(np.isfinite(p), pre[:n]) for p in pred.values())
        np.savez(OUT / f"gapwin-{split}-local.npz", **pred)
        for key, control in [
            ("state", "context"),
            ("forward", "context"),
            ("forward", "state"),
            ("forward", "reverse"),
            ("direction", "context"),
            ("contact", "context"),
            ("forward", "contact"),
            ("forward", "direction"),
            ("raw", "context"),
            ("both", "raw"),
        ]:
            p, q = pred[key], pred[control]
            diff = np.where(pre[:n], (q - y[:n]) ** 2 - (p - y[:n]) ** 2, 0)
            update = np.clip(ref + np.where(pre[:n], 0.5 * (p - q), 0), 0, 1)
            gain = (ref - y[:n]) ** 2 - (update - y[:n]) ** 2
            records.append(
                dict(
                    split=split,
                    model=key,
                    control=control,
                    **interval(dev, w, diff),
                    **{"transfer_" + k: v for k, v in interval(dev, w, gain).items()},
                )
            )
    out = pd.DataFrame(records)
    out.to_csv(OUT / "gapwin.csv", index=False)
    print(out.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
