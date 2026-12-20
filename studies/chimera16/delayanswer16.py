"""Predict a teammate return and unanswered incoming hits without knowing the shooter."""

import numpy as np
import pandas as pd
from delayrisk16 import data
from delaysupport16 import features
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main(repaired=False):
    tag = "prior" if repaired else ""
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, lab, x = data(d, h, repaired)
    t, src, num, own, ally, other = np.load(OUT / "delayreply-local.npy")[r, j].T
    np.testing.assert_array_equal(t > 0, lab > 0)
    hit = num == 1
    scored = r < n
    assert (hit & scored).sum() == 1125
    live = (h[:, -1, :, 5] > 0).reshape(len(d), 2, 5).sum(2)
    z = features(d, h, r, j)
    base = np.c_[x["long"], live[r, j // 5], live[r, 1 - j // 5]]
    variants = {"base": base, **{key: np.c_[base, v] for key, v in z.items()}}
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"delayrisk{tag}-{split}-local.npz")
        np.testing.assert_array_equal(cache["r"], r[scored])
        np.testing.assert_array_equal(cache["j"], j[scored])
        risk = 1 - cache["long"][:, 0]
        archive = {}
        for sec in (1, 2):
            help_hit = (ally > 0) & (ally <= 64 * sec)
            unanswered = ~(help_hit | ((own > 0) & (own <= 64 * sec)))
            for task, y in dict(helper=help_hit, unanswered=unanswered).items():
                pred = {k: np.full(len(risk), np.nan) for k in ("constant", *variants)}
                for _, _, tr, te in folds(d, split == "maps"):
                    a = np.flatnonzero(np.isin(r, tr) & hit)
                    b = np.flatnonzero(np.isin(r, te))
                    if not len(b):
                        continue
                    assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
                    pred["constant"][b] = y[a].mean()
                    for key, v in variants.items():
                        sc = StandardScaler()
                        fit = LogisticRegression(C=0.01, max_iter=400).fit(sc.fit_transform(v[a]), y[a])
                        assert fit.n_iter_.max() < 400
                        pred[key][b] = fit.predict_proba(sc.transform(v[b]))[:, 1]
                assert all(np.isfinite(p).all() for p in pred.values())
                archive[f"{task}{sec}"] = pred["actual"]
                for scope, valid in dict(conditional=hit[scored], joint=np.ones(len(risk), bool)).items():
                    dev = d.iloc[r[scored][valid]].reset_index(drop=True)
                    w = weights(dev)
                    truth = (hit & y)[scored][valid]
                    factor = risk[valid] if scope == "joint" else 1
                    for key, ctrl in [
                        ("base", "constant"),
                        ("team", "base"),
                        ("actual", "team"),
                        ("actual", "wrong"),
                        ("actual", "constant"),
                    ]:
                        p, q = [pred[k][valid] * factor for k in (key, ctrl)]
                        loss = (p - truth) ** 2
                        rows.append(
                            dict(
                                split=split,
                                seconds=sec,
                                target=task,
                                scope=scope,
                                model=key,
                                control=ctrl,
                                n=len(truth),
                                events=truth.sum(),
                                rate=w @ truth,
                                mean=w @ p,
                                brier=w @ loss,
                                **interval(dev, w, (truth - q) ** 2 - loss),
                            )
                        )
        np.savez(OUT / f"delayanswer{tag}-{split}-local.npz", **archive)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"delayanswer{tag}.csv", index=False)
    print(out.query("split=='maps' and model=='actual'").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
