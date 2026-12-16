"""Audit map transfer and time resolution for the objective-phase endpoint."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from phasevalue15 import access, distances
from sklearn.ensemble import HistGradientBoostingClassifier
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def main():
    from features14 import development, make_blocks

    d, h, r, y = development()
    dev, labels, _ = load_forecasts()
    np.testing.assert_array_equal(labels, y[: len(dev)])
    take = np.flatnonzero(h[:, -1, 0, 13] > 0)
    n = (take < len(dev)).sum()
    sub = d.iloc[take].reset_index(drop=True)
    obs = np.load(DEST / "clock_local.npy")[take]
    age = obs[:, 0]
    blocks = make_blocks(sub, h[take], r[take])
    basic = np.column_stack([blocks[k] for k in ("state", "phase", "route", "economy")])
    f = {"basic": basic}
    for k, t in [("clock", age), ("coarse", 5 * np.floor(age / 5)), ("capped", age.clip(max=8))]:
        f[k] = np.column_stack([basic, t, np.maximum(t[:, None] - np.arange(5, 41, 5), 0)])
    z = distances(sub, h[take], obs)
    for i, k in enumerate(("direct", "route")):
        now, delta = access(z[..., i], h[take], age)
        f[k] = np.column_stack([f["clock"], now, now * age[:, None], delta])
    pred = {k: np.full((n, 5), np.nan) for k in f}
    for fold in range(8):
        tr, te = partition(d, fold)
        train = np.flatnonzero(np.isin(take, tr))
        test = np.flatnonzero(np.isin(take, te))
        for name in sorted(sub.iloc[test]["map"].unique()):
            fit = train[sub.iloc[train]["map"].to_numpy() != name]
            ev = test[sub.iloc[test]["map"].to_numpy() == name]
            wt = round_weights(sub.iloc[fit])
            for k, x in f.items():
                a = ((x - x[fit].mean(0)) / x[fit].std(0).clip(min=1e-4)).clip(-6, 6)
                clf = HistGradientBoostingClassifier(
                    max_iter=55,
                    max_leaf_nodes=7,
                    learning_rate=0.07,
                    l2_regularization=2,
                    early_stopping=False,
                    random_state=15,
                )
                clf.fit(a[fit], y[take[fit]], sample_weight=wt / wt.mean())
                np.testing.assert_array_equal(clf.classes_, np.arange(5))
                pred[k][ev] = clf.predict_proba(a[ev])
        print(fold, flush=True)
    truth = np.eye(5)[y[take[:n]]]
    rows = []
    scores = {k: ((v - truth) ** 2).sum(1) for k, v in pred.items()}
    data = sub.iloc[:n]
    w = weights(data)
    for k, v in pred.items():
        np.testing.assert_allclose(v.sum(1), 1)
        if k == "basic":
            continue
        for ctrl in ("basic", "clock"):
            if k == ctrl:
                continue
            diff = scores[ctrl] - scores[k]
            row = interval(data, w, diff)
            by = pd.Series(w * diff).groupby(data["map"].to_numpy()).sum()
            rows.append(
                dict(
                    control=ctrl, recipe=k, reference=w @ scores[ctrl], brier=w @ scores[k], maps=(by > 0).sum(), **row
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "phasemap.csv", index=False)


if __name__ == "__main__":
    main()
