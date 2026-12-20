"""Nested spectator plant probabilities as inputs for round prediction, development only."""

import numpy as np
import pandas as pd
from eventowner16 import designs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from plantcall16 import features
from sklearn.linear_model import LogisticRegression


def predict(x, y, a, b):
    fit = LogisticRegression(C=0.1, max_iter=600).fit(x[a], y[a])
    assert fit.n_iter_.max() < 600
    return fit.predict_proba(x[b])


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    ix, order, xs = features(d, h)
    baseline = designs(d, h)[0]["step"][ix]
    direct = np.c_[baseline, xs["full"]]
    delay = np.load(OUT / "plantregion-local.npz")["delay"][ix]
    event = (delay > 0) & (delay <= 20)
    targets = {}
    for source, file in [("original", "plantregion"), ("floor", "plantfloor")]:
        region = np.load(OUT / f"{file}-local.npz")["region"][ix]
        assert np.isin(region[event], [0, 1]).all()
        targets[source] = np.where(event, 1 + (region != order[:, 0]).astype(int), 0)
    # Each group contributes sum, maximum, advance and weighted advance per region.
    offset = xs["state"].shape[1] + 1
    route = xs["full"]
    near = route[:, offset] > route[:, offset + 8]
    far = route[:, offset + 4] > route[:, offset + 12]
    both = route[:, offset] > 0
    rows = []
    for split in ("teams", "maps"):
        check = np.load(OUT / f"plantcall-{split}-local.npz")["full"]
        preds = {}
        visits = np.zeros(n, int)
        for _, _, tr, te in folds(d, split == "maps"):
            train = np.flatnonzero(np.isin(ix, tr))
            test = np.flatnonzero(np.isin(ix, te))
            if not len(test):
                continue
            visits[ix[test]] += 1
            assert not set(d.series.iloc[ix[train]]) & set(d.series.iloc[ix[test]])
            group = pd.factorize(d.series.iloc[ix[train]], sort=True)[0] % 3
            scores = {}
            for source, label in targets.items():
                if source == "floor" and np.array_equal(label[train], targets["original"][train]):
                    scores[source] = scores["original"]
                    continue
                p = np.zeros((len(ix), 3))
                for a, b in [(train[group != k], train[group == k]) for k in range(3)] + [(train, test)]:
                    p[b] = predict(xs["full"], label, a, b)
                np.testing.assert_allclose(p[np.r_[train, test]].sum(1), 1)
                if source == "original":
                    np.testing.assert_allclose(p[test], check[test], atol=1e-9)
                scores[source] = p[:, 1:]
            extra = {key: np.c_[direct, val] for key, val in scores.items()}
            total = scores["original"].sum(1)
            extra["total"] = np.c_[direct, total]
            extra["clock"] = np.c_[direct, total, total * xs["carrier"][:, 0]]
            extra["compact"] = np.c_[baseline, total]
            extra["availability"] = np.c_[baseline, both]
            extra["escort"] = np.c_[baseline, both, near]
            extra["other"] = np.c_[baseline, both, far]
            extra["joint"] = np.c_[baseline, both, near, total, total * near]
            for name, x in dict(base=baseline, direct=direct, **extra).items():
                preds.setdefault(name, np.zeros(n))[ix[test]] = predict(x, y[ix], train, test)[:, 1]
        np.testing.assert_array_equal(visits, np.isin(np.arange(n), ix))
        np.savez(OUT / f"plantbridge-{split}-local.npz", **preds)
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        for key, p in preds.items():
            controls = dict(
                compact=["base"],
                availability=["base"],
                escort=["availability", "other"],
                other=["availability"],
                joint=["compact", "escort", "base"],
            )
            for ctrl in controls.get(key, ("base", "direct", "original", "total")):
                if key == ctrl or key == "base" or (key == "direct" and ctrl != "base"):
                    continue
                gain = (preds[ctrl] - y[:n]) ** 2 - (p - y[:n]) ** 2
                adj = np.clip(ref + 0.5 * (p - preds[ctrl]), 0, 1)
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        control=ctrl,
                        eligible_gain=w @ gain / w[visits > 0].sum(),
                        incumbent_gain=w @ ((ref - y[:n]) ** 2 - (adj - y[:n]) ** 2),
                        **interval(dev, w, gain),
                    )
                )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "plantbridge.csv", index=False)


if __name__ == "__main__":
    main()
