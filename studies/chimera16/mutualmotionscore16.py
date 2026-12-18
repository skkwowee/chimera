"""Paired attribution of next-player and winner changes to motion and steps."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from mutual16 import targets
from mutualscore16 import direction, pool
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression


def main(profile="mutualmotion", controls=("cover", "motion", "event")):
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:n, -1, :, 5] > 0
    target = targets()
    state = np.c_[context(d, h)[1], pool(target)]
    w = weights(dev)
    y = dev.win.to_numpy()
    target = target[:n]
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        slope = np.full((n, 4), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            model = LogisticRegression(C=0.25, max_iter=500).fit(state[tr], d.win.to_numpy()[tr])
            slope[te] = model.coef_[0, -4:] * ref[te, None] * (1 - ref[te, None])
        pred = dict(np.load(OUT / f"{profile}-{split}-local.npz"))

        if profile == "holdlead":
            forecasts = {
                k: (ref + 0.5 * ((pool(p) - pool(pred["motion"])) * slope).sum(1)).clip(0, 1) for k, p in pred.items()
            }
            np.savez(OUT / f"holdwin-{split}-local.npz", ref=ref, **forecasts)

        def loss(p):
            return ((p - target) ** 2).sum(2)

        for k, p in pred.items():
            np.testing.assert_allclose(p.sum(2), 1, atol=1e-6)
            assert p.min() >= 0 and p[:, :, 10][~live].min() > 0.999
            error = loss(p)
            dr = direction(p)
            for name in controls:
                old = pred[name]
                win = (ref + 0.5 * ((pool(p) - pool(old)) * slope).sum(1)).clip(0, 1)
                gain = (loss(old) - error).sum(1) / live.sum(1).clip(min=1)
                stats = interval(dev, w, gain)
                rows.append(
                    dict(
                        split=split,
                        model=k,
                        control=name,
                        brier=error[live].mean(),
                        delta=loss(old)[live].mean() - error[live].mean(),
                        direction_brier=((dr - direction(target)) ** 2).sum(2)[live].mean(),
                        win_brier=w @ (win - y) ** 2,
                        ece=score(win, y, w)["ece"],
                        **{"player_" + key: v for key, v in stats.items()},
                        **interval(dev, w, (ref - y) ** 2 - (win - y) ** 2),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / f"{profile}score.csv", index=False)


if __name__ == "__main__":
    main()
