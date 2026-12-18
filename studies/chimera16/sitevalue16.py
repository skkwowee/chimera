"""Separate changes in predicted plant chance from conditional round results."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from plantvalue16 import future_plant
from sitecontrolscore16 import design
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ix, test, models, _, _ = design(d, h, n)
    plant = (np.load(OUT / "objective-labels-local.npy")[:, :, 0].any(1) | future_plant(d).astype(bool))[ix]
    win = d.win.to_numpy()
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        mix = np.load(OUT / f"territorymix-{split}-local.npz")
        ref = np.where(h[:n, -1, 0, 13] > 0, mix["pressure"], mix["pressure_player"])
        raw = {k: np.full((len(test), 3), np.nan) for k in ("base", "both", "peer", "carrier")}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.isin(ix, tr)
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            assert not np.intersect1d(tr, te).size
            for k, v in raw.items():
                x = models[k]
                for j, (use, target) in enumerate([(a, plant), (a & ~plant, win[ix]), (a & plant, win[ix])]):
                    fit = LogisticRegression(C=0.25, max_iter=400).fit(x[use], target[use])
                    v[b, j] = fit.predict_proba(x[b])[:, 1]
        base = raw["base"]
        for k, v in raw.items():
            if k == "base":
                continue
            assert np.isfinite(v).all()
            rate = (v[:, 0] - base[:, 0]) * (base[:, 2] - base[:, 1])
            no = (1 - v[:, 0]) * (v[:, 1] - base[:, 1])
            yes = v[:, 0] * (v[:, 2] - base[:, 2])
            for key, delta in dict(rate=rate, not_planted=no, planted=yes, combined=rate + no + yes).items():
                pred = ref.copy()
                pred[test] = np.clip(ref[test] + 0.5 * delta, 0, 1)
                loss = (pred - win[:n]) ** 2
                rows.append(
                    dict(
                        split=split,
                        route=k,
                        component=key,
                        brier=w @ loss,
                        ece=score(pred, win[:n], w)["ece"],
                        **interval(dev, w, (ref - win[:n]) ** 2 - loss),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "sitevalue.csv", index=False)


if __name__ == "__main__":
    main()
