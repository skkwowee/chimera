"""Train-only weighting and one-second combat attribution on competing events."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from plantcall16 import features
from plantcompete16 import labels
from plantrole16 import roles
from plantvision16 import cues
from sklearn.linear_model import LogisticRegression

KEYS = ["series", "demo", "round"]


def schemes(f):
    count = f.groupby(KEYS).series.transform("size").to_numpy()
    values = dict(window=np.ones(len(f)), root=1 / np.sqrt(count), round=1 / count, series=weights(f))
    return {k: w / w.mean() for k, w in values.items()}


def fit(x, y, a, b, w):
    model = LogisticRegression(C=0.1, max_iter=600).fit(x[a], y[a], sample_weight=w)
    assert model.n_iter_.max() < 600
    return model.predict_proba(x[b])


def main():
    d, h, _, _ = development()
    ix, order, xs = features(d, h)
    f = d.iloc[ix].reset_index(drop=True)
    mask = ix < len(load_forecasts()[0])
    dev = f[mask].reset_index(drop=True)
    y = labels(d, ix)
    x = np.c_[xs["full"], cues(d, h, ix)["team"]]
    role = roles(d, h, ix, order)
    delay = np.load(OUT / "plantregion-local.npz")["delay"][ix[mask]]
    outside = xs["carrier"][mask, 3] == 0
    rows = []
    calls = []
    for split in ("teams", "maps"):
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(ix, tr))
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            assert not set(f.series.iloc[a]) & set(f.series.iloc[b])
            sw = schemes(f.iloc[a])
            designs = {key: (x, w) for key, w in sw.items()}
            designs.update({key: (np.c_[x, v], sw["round"]) for key, v in role.items()})
            for key, (z, w) in designs.items():
                p = pred.setdefault(key, np.full((len(dev), 3), np.nan))
                assert np.isnan(p[b]).all()
                p[b] = fit(z, y, a, b, w)
        np.testing.assert_allclose(pred["window"], np.load(OUT / f"plantcompete-{split}-local.npz")["team"], atol=1e-8)
        np.savez(OUT / f"plantweight-{split}-local.npz", **pred)
        for key, p in pred.items():
            np.testing.assert_allclose(p.sum(1), 1)
            idx = dev[p[:, 1] >= 0.6].sort_values("seconds").drop_duplicates(KEYS).index.to_numpy()
            use = idx[outside[idx]]
            t = delay[use]
            hit = t <= 20
            calls.append(
                dict(
                    split=split,
                    model=key,
                    calls=len(t),
                    hits=hit.sum(),
                    false_alerts=(~hit).sum(),
                    early=((t >= 5) & hit).sum(),
                    mean=p[use, 1].mean(),
                    precision=hit.mean(),
                    median_lead=np.median(t[hit]),
                )
            )
        for scoring, w in schemes(dev).items():
            if scoring == "root":
                continue
            w = w / w.sum()
            for target, j in [("plant", 1), ("end", 2)]:
                truth = y[mask] == j
                for key, ctrl in [
                    ("root", "window"),
                    ("round", "window"),
                    ("series", "window"),
                    ("series", "round"),
                    ("move", "round"),
                    ("team", "move"),
                    ("actual", "team"),
                    ("actual", "wrong"),
                    ("actual", "lag"),
                    ("actual", "round"),
                ]:
                    p = pred[key][:, j]
                    q = pred[ctrl][:, j]
                    loss = (p - truth) ** 2
                    rows.append(
                        dict(
                            split=split,
                            scoring=scoring,
                            target=target,
                            model=key,
                            control=ctrl,
                            rate=w @ truth,
                            mean=w @ p,
                            brier=w @ loss,
                            **interval(dev, w, (q - truth) ** 2 - loss),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "plantweight.csv", index=False)
    print(out.query("scoring=='series'").to_string(index=False))
    alerts = pd.DataFrame(calls)
    alerts.to_csv(OUT / "plantweightcalls.csv", index=False)
    print(alerts.to_string(index=False))


if __name__ == "__main__":
    main()
