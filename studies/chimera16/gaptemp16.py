"""Temperature from cross-fitted unique next shooters inside each training fold.
Inner windows cover all eligible shots, outer evaluation uses fixed alerts.
Conditional log loss only applies when a unique shooter exists.
"""

import numpy as np
import pandas as pd
from gaplatent16 import objective
from gapname16 import dataset
from history16 import OUT, folds
from scipy.optimize import minimize, minimize_scalar
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


def soften(p, t):
    q = p ** (1 / t)
    return q / q.sum(1, keepdims=True)


def loss(p, y):
    return -np.log(p[np.arange(len(y)), y])


def main():
    d, _, r, shot, target, actor, _, e, i, j, _, _, features, label = dataset()
    x = features["state"]
    first = shot.min(1)
    unique = (first <= 192) & ((shot == first[:, None]).sum(1) == 1)
    designs = dict(pair=(target, label), later=(unique & (first >= 32), np.where(target[e], label, actor[e] == i)))
    series = d.series.to_numpy()[r]
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaplatent-{split}-local.npz")
        calls = np.searchsorted(r, z["r"])
        np.testing.assert_array_equal(r[calls], z["r"])
        temps = {k: np.full(len(calls), np.nan) for k in designs}
        for _, _, tr, te in folds(d, split == "maps"):
            outer = np.isin(r[calls], te)
            if not outer.any():
                continue
            idx = np.flatnonzero(np.isin(r, tr) & unique)
            assert not set(series[idx]) & set(series[calls[outer]])
            pred = {k: np.full((len(idx), 10), np.nan) for k in designs}
            for u, v in GroupKFold(3).split(idx, groups=series[idx]):
                assert not set(series[idx[u]]) & set(series[idx[v]])
                train = np.isin(r, r[idx[u]]) & unique
                assert train.sum() == len(u)
                lut = np.full(len(r), -1)
                lut[idx[v]] = np.arange(len(v))
                b = lut[e] >= 0
                scale = StandardScaler().fit(x[train[e]])
                xb = scale.transform(x[b])
                for key, (use, allow) in designs.items():
                    valid = train & use
                    a = valid[e]
                    f = objective(scale.transform(x[a]), valid.cumsum()[e[a]] - 1, allow[a])
                    result = minimize(f, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
                    assert result.success
                    scores = np.full((len(v), 10, 10), -np.inf)
                    scores[lut[e[b]], i[b], j[b]] = xb @ result.x
                    p = np.exp(scores - scores.max((1, 2), keepdims=True)).sum(2)
                    pred[key][v] = p / p.sum(1, keepdims=True)
            for key, p in pred.items():
                assert np.isfinite(p).all()

                def cost(t, p=p, y=actor[idx]):
                    return loss(soften(p, t), y).mean()

                opt = minimize_scalar(cost, bounds=(0.4, 3), method="bounded")
                assert opt.success and np.isnan(temps[key][outer]).all()
                temps[key][outer] = opt.x
        use = unique[calls]
        y = actor[calls[use]]
        group = pd.factorize(series[calls[use]])[0]
        n = group.max() + 1
        boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        for key, temp in temps.items():
            assert np.isfinite(temp).all()
            p = z[key][use].sum(2)
            for mode, q in dict(cross=soften(p, temp[use, None]), raw=p).items():
                err = loss(q, y)
                if key == "pair" and mode == "cross":
                    ref = err
                gain = boot @ np.bincount(group, ref - err) / (boot @ np.bincount(group))
                top = np.argsort(-q, axis=1)[:, :2]
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        mode=mode,
                        n=len(y),
                        temperature=temp[use].mean() if mode == "cross" else 1,
                        mean_top=q.max(1).mean(),
                        accuracy=(q.argmax(1) == y).mean(),
                        top_two=(top == y[:, None]).any(1).mean(),
                        mean_two=np.take_along_axis(q, top, 1).sum(1).mean(),
                        nll=err.mean(),
                        gain=(ref - err).mean(),
                        low=np.quantile(gain, 0.025),
                        high=np.quantile(gain, 0.975),
                    )
                )
        np.savez(OUT / f"gaptemp-{split}-local.npz", r=r[calls], **temps)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gaptemp.csv", index=False)
    print(df.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
