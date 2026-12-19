"""Separate changes in training composition from changes within comparable game states."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from routeeconomy16 import features
from sklearn.linear_model import LogisticRegression


def cells(d, h):
    live = h[:, -1, :, 5] > 0
    count = live.reshape(-1, 2, 5).sum(2)
    gear = (h[:, -1, :, 7] * live).reshape(-1, 2, 5).sum(2) / count.clip(min=1)
    buy = np.digitize(gear, [1500, 4000])
    phase = np.digitize(d.seconds.to_numpy(), [30, 65])
    balance = np.sign(count[:, 0] - count[:, 1])
    maps = d["map"].to_numpy()
    return dict(
        buy=buy,
        state=np.c_[buy, phase, balance],
        map=maps[:, None],
        joint=np.column_stack([pd.factorize(maps)[0], buy, phase, balance]),
    )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    groups = cells(d, h)
    models, pre = features(d, h)
    z = models["clock_linear"]
    rows = []
    for split in ("teams", "maps"):
        clock = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        cached = np.load(OUT / f"clockweights-{split}-local.npz")
        old = cached["window"][1]
        raw = dict(series=cached["series"][1])
        visited = np.zeros(n, int)
        for num, (_, _, tr, te) in enumerate(folds(d, split == "maps")):
            tr = tr[pre[tr]]
            te = te[pre[te]]
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            visited[te] += 1
            weights0 = 1 / d.iloc[tr].groupby("series").series.transform("size").to_numpy()
            weights0 /= weights0.mean()
            rules = {}
            for label, x in groups.items():
                ix = pd.factorize(pd.MultiIndex.from_arrays(x[tr].T))[0]
                size = np.bincount(ix)
                avg = np.bincount(ix, weights=weights0) / size
                rules[label + "_mix"] = avg[ix]
                rules[label + "_within"] = weights0 / avg[ix]
                np.testing.assert_allclose(np.bincount(ix, weights=rules[label + "_within"]), size)
                if label == "joint":
                    rng = np.random.default_rng(340 + num)
                    perm = np.lexsort((rng.random(len(ix)), ix))
                    shuffled = np.empty(len(ix))
                    shuffled[np.argsort(ix)] = weights0[perm]
                    np.testing.assert_allclose(np.bincount(ix, weights=shuffled), avg * size)
                    rules["joint_shuffle"] = shuffled
            for key, v in rules.items():
                np.testing.assert_allclose(v.mean(), 1)
                pred = raw.setdefault(key, np.zeros(n))
                fit = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr], sample_weight=v)
                pred[te] = fit.predict_proba(z[te])[:, 1]
        np.testing.assert_array_equal(visited, pre[:n])
        for key, p in raw.items():
            assert (p[pre[:n]] > 0).all()
            q = np.clip(clock + 0.5 * (p - old), 0, 1)
            np.testing.assert_array_equal(clock[~pre[:n]], q[~pre[:n]])
            loss = (q - y[:n]) ** 2
            gain = (clock - y[:n]) ** 2 - loss

            def omit(col, gain=gain):
                by = pd.Series(w * gain).groupby(dev[col].to_numpy()).sum()
                keep = ~dev[col].isin(by.nlargest(2).index).to_numpy()
                return np.average(gain[keep], weights=w[keep])

            rows.append(
                dict(
                    split=split,
                    rule=key,
                    brier=w @ loss,
                    ece=score(q, y[:n], w)["ece"],
                    logloss=-w @ np.log(np.where(y[:n], q, 1 - q).clip(1e-7, 1)),
                    omit_series=omit("series"),
                    omit_maps=omit("map"),
                    **interval(dev, w, gain),
                )
            )
        np.savez(OUT / f"weightmix-{split}-local.npz", **raw)
    pd.DataFrame(rows).to_csv(OUT / "weightmix.csv", index=False)


if __name__ == "__main__":
    main()
