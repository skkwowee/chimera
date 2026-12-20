"""Nested development transfer of immediate and delayed shot probabilities.
Outer team/map splits for both tasks. Inside outer training, hold out
whole series for every intermediate prediction consumed by the winner fit.
"""

import numpy as np
import pandas as pd
from duohazard16 import build, cues, fit
from formdefense16 import design_blocks
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


def risks(x, series, first, second, train, test):
    quiet = first >= 32
    one = first <= 192
    two = second <= 192
    z = np.full((len(x), 3), np.nan)

    def forecast(a, b):
        assert not set(series[a]) & set(series[b])
        assert np.isnan(z[b]).all()
        q = fit(x, quiet, a, b)
        p = fit(x, one, a & quiet, b)
        f = fit(x, two, a & quiet & one, b)
        z[b] = np.c_[1 - q, q * p, q * p * f]

    ix = np.flatnonzero(train)
    for _, b in GroupKFold(3).split(ix, groups=series[ix]):
        dest = np.zeros(len(x), bool)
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
    r, s, _, state, _, first, second = build(d, h)
    rows, _, _, now, prior, _ = cues(d, h)
    assert np.array_equal(rows, r)
    x = np.c_[state, prior[:, 4], now[:, 4]]
    base, pre, _, _ = design_blocks(d, h)

    def pack(v):
        z = np.zeros((len(d), 2, v.shape[1]))
        z[r, s] = v
        return z.reshape(len(d), -1)

    eligible = pack(np.ones((len(r), 1)))
    context = np.c_[base["full"], eligible]
    raw = np.c_[context, pack(x)]
    records = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"duohazard-{split}-local.npz")
        assert np.array_equal(cache["r"], r[r < n]) and np.array_equal(cache["side"], s[r < n])
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        pred = {key: np.full(n, np.nan) for key in ("context", "raw", "pair", "early", "stages", "both", "raw_early")}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = tr[pre[tr]], te[pre[te]]
            if not len(b):
                continue
            assert not set(d.series.iloc[a]) & set(d.series.iloc[b])
            test = np.isin(r, te)
            z = risks(x, d.series.to_numpy()[r], first, second, np.isin(r, tr), test)
            np.testing.assert_allclose(z[test, 2], cache["steps"][test[r < n]], atol=1e-7)
            models = dict(
                context=context,
                raw=raw,
                pair=np.c_[context, pack(z[:, 2:])],
                early=np.c_[context, pack(z[:, :1])],
                stages=np.c_[context, pack(z)],
                both=np.c_[raw, pack(z)],
                raw_early=np.c_[raw, pack(z[:, :1])],
            )
            for key, v in models.items():
                m = LogisticRegression(C=0.1, max_iter=500).fit(v[a], y[a])
                assert m.n_iter_.max() < 500 and np.isnan(pred[key][b]).all()
                pred[key][b] = m.predict_proba(v[b])[:, 1]
        assert all(np.array_equal(np.isfinite(p), pre[:n]) for p in pred.values())
        np.savez(OUT / f"duowin-{split}-local.npz", **pred)
        for key, control in [
            ("raw", "context"),
            ("pair", "context"),
            ("early", "context"),
            ("stages", "context"),
            ("stages", "early"),
            ("both", "raw"),
            ("both", "raw_early"),
            ("both", "stages"),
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
    out.to_csv(OUT / "duowin.csv", index=False)
    print(out.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
