"""Score event-relative time and player access against the five-way endpoint."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checksubstitute15 import interval
from phasevalue15 import access, distances
from sixscene15 import update
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def main():
    from features14 import development, make_blocks

    d, h, r, y = development()
    dev, labels, m = load_forecasts()
    np.testing.assert_array_equal(labels, y[: len(dev)])
    selected = update(construct(m["candidate"])["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2))
    take = np.flatnonzero(h[:, -1, 0, 13] > 0)
    data = d.iloc[take].reset_index(drop=True)
    obs = np.load(DEST / "clock_local.npy")[take]
    n = (take < len(dev)).sum()
    history = h[take]
    parts = make_blocks(data, history, r[take])
    basic = np.column_stack([parts[k] for k in ("state", "phase", "route", "economy")])
    age = obs[:, 0]
    knots = np.maximum(age[:, None] - np.arange(5, 41, 5), 0)
    clock = np.column_stack([basic, age, knots])
    f = {"basic": basic, "clock": clock}
    dist = distances(data, history, obs)
    for j, tag in enumerate(("direct", "route")):
        now, delta = access(dist[..., j], history, age)
        f[tag] = np.column_stack([clock, now, now * age[:, None]])
        f[tag + "_past"] = np.column_stack([f[tag], delta])
    pred = {key: np.full((n, 5), np.nan) for key in f}
    table = []
    sub = dev.iloc[take[:n]]
    w = weights(dev)[take[:n]]
    sw = weights(sub)
    base = selected[take[:n]]
    truth = np.eye(5)[y[take[:n]]]
    ref = ((selected - np.eye(5)[labels]) ** 2).sum(1)
    for family in ("linear", "tree"):
        for fold in range(8):
            tr, te = partition(d, fold)
            train = np.flatnonzero(np.isin(take, tr))
            test = np.flatnonzero(np.isin(take, te))
            wt = round_weights(data.iloc[train])
            for key, x in f.items():
                z = ((x - x[train].mean(0)) / x[train].std(0).clip(min=1e-4)).clip(-6, 6)
                clf = (
                    LogisticRegression(C=0.02, max_iter=500)
                    if family == "linear"
                    else HistGradientBoostingClassifier(
                        max_iter=55,
                        max_leaf_nodes=7,
                        learning_rate=0.07,
                        l2_regularization=2,
                        early_stopping=False,
                        random_state=15,
                    )
                )
                clf.fit(z[train], y[take[train]], sample_weight=wt / wt.mean())
                np.testing.assert_array_equal(clf.classes_, np.arange(5))
                pred[key][test] = clf.predict_proba(z[test])
        for part in ("all", "end"):
            scores = {"selected": ref[take[:n]]}
            for key, p in pred.items():
                np.testing.assert_allclose(p.sum(1), 1)
                q = 0.75 * base + 0.25 * p
                if part == "end":
                    q[:, :3] = base[:, :3] * ((1 - q[:, 3:].sum(1)) / base[:, :3].sum(1))[:, None]
                np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)
                scores[key] = ((q - truth) ** 2).sum(1)
            for ctrl, key in [("selected", k) for k in f] + [
                ("basic", "clock"),
                ("clock", "route"),
                ("route", "route_past"),
                ("direct", "direct_past"),
            ]:
                delta = scores[ctrl] - scores[key]
                result = interval(sub, w, delta)
                table.append(
                    dict(
                        family=family,
                        part=part,
                        control=ctrl,
                        recipe=key,
                        overall=weights(dev) @ ref - w @ (scores["selected"] - scores[key]),
                        phase=sw @ scores[key],
                        **result,
                    )
                )
    t = pd.DataFrame(table)
    print(t[t.control == "selected"].sort_values("overall").round(6).to_string(index=False))
    t.to_csv(DEST / "phaseend.csv", index=False)


if __name__ == "__main__":
    main()
