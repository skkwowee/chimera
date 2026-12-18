"""Cross-fit HE severity and transfer expected damage changes to round odds."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    z = np.load(OUT / "blastbody-local.npz")
    r, i, j = z["r"], z["i"], z["j"]
    a, b, c = np.load(OUT / "blastlabels-local.npy")[r, i, j].T
    target = np.c_[a / 100, b, c > 0]
    static = np.c_[z["base"], z["still"]]
    variants = dict(
        time=z["base"],
        distance=static[:, :4],
        torso=static[:, :5],
        body=static,
        reverse=np.c_[static, z["reverse"]],
        move=np.c_[static, z["move"]],
        dual=np.c_[static, z["move"], z["soft"]],
    )

    def totals(t):
        buf = np.zeros((len(d), 2, 3))
        np.add.at(buf, (r, i // 5), t)
        return buf.reshape(len(d), 6)

    x = np.c_[context(d, h)[1], totals(target)]
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    mask = r < n
    for split in ("maps", "teams"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        slope = np.full((n, 6), np.nan)
        forecasts = {k: np.zeros_like(target) for k in variants}
        seen = np.zeros(len(r))
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            reg = LogisticRegression(C=0.25, max_iter=500).fit(x[tr], d.win.to_numpy()[tr])
            slope[te] = reg.coef_[0, -6:] * ref[te, None] * (1 - ref[te, None])
            train = np.isin(r, tr)
            test = np.isin(r, te)
            seen[test] += 1
            if not test.any():
                continue
            for k, v in variants.items():
                model = ExtraTreesRegressor(n_estimators=48, min_samples_leaf=8, random_state=16)
                forecasts[k][test] = model.fit(v[train], target[train]).predict(v[test])
        np.testing.assert_array_equal(seen, mask)
        for k, p in forecasts.items():
            err = p[mask] - target[mask]
            total = totals(p - target)[:n].reshape(n, 2, 3).sum(1)[:, 0]
            delta = totals(p - forecasts["time"])[:n]
            win = (ref + 0.5 * (delta * slope).sum(1)).clip(0, 1)
            rows.append(
                dict(
                    split=split,
                    model=k,
                    pairs=mask.sum(),
                    hits=(c[mask] > 0).sum(),
                    kills=b[mask].sum(),
                    hp_rmse=100 * np.mean(err[:, 0] ** 2) ** 0.5,
                    hp_mae=100 * np.mean(abs(err[:, 0])),
                    window_rmse=100 * np.mean(total[np.unique(r[mask])] ** 2) ** 0.5,
                    kill_brier=np.mean(err[:, 1] ** 2),
                    hit_brier=np.mean(err[:, 2] ** 2),
                    win_brier=w @ (win - y) ** 2,
                    ece=score(win, y, w)["ece"],
                    **interval(dev, w, (ref - y) ** 2 - (win - y) ** 2),
                )
            )
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "blastvalue.csv", index=False)


if __name__ == "__main__":
    main()
