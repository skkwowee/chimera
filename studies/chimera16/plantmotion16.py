"""Separate movement from position in near/far 20-second plant forecasting.
Use identical region ordering, histories and folds. Include each call only once.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from plantcall16 import features
from sklearn.linear_model import LogisticRegression


def variants(xs):
    x = xs["full"]
    assert x.shape[1] == 36
    np.testing.assert_array_equal(x[:, :22], xs["team"])
    np.testing.assert_allclose(x[:, 30:32], x[:, [14, 18]] * x[:, [22, 26]])
    np.testing.assert_allclose(x[:, 34:36], x[:, 8:10] * x[:, [24, 28]])
    cols = np.arange(36)
    cm = [8, 9]
    am = [16, 17, 20, 21]
    dm = [24, 25, 28, 29]
    dp = [22, 23, 26, 27]
    joint = [34, 35]

    def omit(indices):
        return x[:, np.setdiff1d(cols, indices)]

    return dict(
        full=x,
        static=omit(cm + am + dm + joint),
        carrier_move=omit(am + dm + joint),
        no_ct_move=omit(dm + joint),
        no_peer_move=omit(am),
        no_carrier_move=omit(cm + joint),
        no_cross=x[:, :30],
        no_ct_pos=omit(dp + [30, 31, 32, 33, 25, 29]),
        attack=xs["team"],
    )


def main():
    d, h, _, _ = development()
    ix, order, xs = features(d, h)
    n = len(load_forecasts()[0])
    use = ix < n
    f = d.iloc[ix[use]].reset_index(drop=True)
    keys = ["series", "demo", "round"]
    label = np.load(OUT / "plantregion-local.npz")
    delay = label["delay"][ix]
    y = np.where((delay > 0) & (delay <= 20), 1 + (order[:, 0] != label["region"][ix]).astype(int), 0)
    outside = xs["carrier"][use, 3] == 0
    rows = []
    calls = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"plantcall-{split}-local.npz")
        pred = {}
        for model, x in variants(xs).items():
            p = pred[model] = np.full((use.sum(), 3), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.isin(ix, tr)
                test = np.flatnonzero(np.isin(ix, te))
                if not len(test):
                    continue
                assert not train[test].any() and np.isnan(p[test]).all()
                fit = LogisticRegression(C=0.1, max_iter=400).fit(x[train], y[train])
                assert fit.n_iter_.max() < 400
                p[test] = fit.predict_proba(x[test])
            np.testing.assert_allclose(p.sum(1), 1)
            if model in ("full", "attack"):
                np.testing.assert_allclose(p, cache["full" if model == "full" else "team"], atol=1e-9)
            loc = f[p[:, 1:].max(1) >= 0.6].sort_values("seconds").drop_duplicates(keys).index.to_numpy()
            for scope, ids in dict(all=loc, outside=loc[outside[loc]]).items():
                hit = p[ids, 1:].argmax(1) + 1 == y[ids]
                lead = delay[ids][hit]
                calls.append(
                    dict(
                        split=split,
                        model=model,
                        scope=scope,
                        calls=len(ids),
                        hits=hit.sum(),
                        precision=hit.mean(),
                        lead5=(lead >= 5).sum(),
                        lead10=(lead >= 10).sum(),
                        median=np.median(lead),
                    )
                )
        np.savez(OUT / f"plantmotion-{split}-local.npz", **pred)
        for scope, sel in dict(all=np.ones(len(f), bool), outside=outside).items():
            s = f[sel]
            w = weights(s)
            loss = {k: ((v[sel] - np.eye(3)[y[use][sel]]) ** 2).sum(1) for k, v in pred.items()}
            for name, v in loss.items():
                gain = v - loss["full"]
                by = pd.Series(w * gain).groupby(s.series.to_numpy()).sum()
                keep = ~s.series.isin(by.nlargest(2).index).to_numpy()
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        reference=name,
                        brier=w @ v,
                        omit_two=np.average(gain[keep], weights=w[keep]),
                        **interval(s, w, gain),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "plantmotion.csv", index=False)
    pd.DataFrame(calls).to_csv(OUT / "plantmotioncalls.csv", index=False)
    print(out[out.scope == "outside"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
