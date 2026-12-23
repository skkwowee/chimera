"""Calibrate using only inner series-held forecasts from each outer train set.
No test label informs scaling or stacking."""

import numpy as np
import pandas as pd
from crocoitepivotscore16 import m, score, units
from crocoiterescuecal16 import FILE, NEST, development, g, layout, sample
from crocoitewhowindow16 import FILE as WINDOW
from scipy.optimize import minimize
from scipy.special import expit, logit


def calibrate(p, y, a, t):
    x = np.c_[np.ones(len(y)), logit(np.clip(p, 0.00001, 0.99999))]
    train = x[a]

    def cost(beta):
        eta = train @ beta
        return np.logaddexp(0, eta).sum() - eta @ y[a] + 2 * (beta[1:] @ beta[1:]), train.T @ (
            expit(eta) - y[a]
        ) + 4 * np.r_[0, beta[1:]]

    result = minimize(cost, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    assert result.success
    return expit(x[t] @ result.x)


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    keep = masks["hidden"]
    s = w[keep]
    select = np.searchsorted(np.flatnonzero(keep), take)
    scopes = units(b, r, dict(all=u >= 0, t=u < 5, ct=u >= 5))
    with np.load(WINDOW) as f:
        lag = f["first"][take] - 16
    rows = []
    with np.load(FILE) as f, np.load(NEST) as h:
        for file in (f, h):
            np.testing.assert_array_equal(file["w"], s)
            np.testing.assert_array_equal(file["slot"], slot[keep])
        truth = h["y"]
        y = truth[:, 2].astype(float)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = {}
            multi = h[split + "_full"]
            single = h[split + "_single"][:, :, 0]
            grid = f[split + "_grid"]
            sequence = f[split + "_sequence"]
            static = f[split + "_static"]
            zero = f[split + "_zero"]
            for j, (a, t) in enumerate(zip(tr[:, s], te[:, s], strict=True)):
                p = multi[j]
                designs = dict(
                    single=single[j],
                    grid=grid[j],
                    zero=zero[j],
                    static=static[j],
                    sequence=sequence[j],
                    multi=p[:, 2],
                    condition=p[:, [0, 8]],
                    compete=p[:, [0, 2, 3, 8]],
                    fusion=np.c_[single[j], grid[j], sequence[j]],
                    context=np.c_[single[j], grid[j], sequence[j], p[:, [0, 2, 3, 7, 8]]],
                )
                for name, v in designs.items():
                    pred.setdefault(name, np.zeros(len(y)))[t] = calibrate(v, y, a, t)
                    if v.ndim == 1:
                        pred.setdefault("raw_" + name, np.zeros(len(y)))[t] = v[t]
            loss = {k: ((p[select] - y[select]) ** 2)[:, None] for k, p in pred.items()}
            for name in ("single", "context"):
                score(rows, d, scopes, split, name, loss, ["before"], name)
            for name in ("raw_single", "single", "grid", "sequence", "fusion", "context"):
                p = pred[name][select]
                order = np.lexsort((u, -p, r))
                best = order[np.unique(r[order], return_index=True)[1]]
                for cut in (0, 0.1, 0.2, 0.3):
                    pick = best[p[best] >= cut]
                    if not len(pick):
                        continue
                    good = pick[y[select[pick]] > 0]
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope="opening",
                            design=name,
                            n=len(pick),
                            cut=cut,
                            hits=len(good),
                            forecast=p[pick].mean(),
                            aim=truth[select[pick], 5].sum(),
                            late=truth[select[pick], 3].sum(),
                            lead=np.median(lag[good]) / 64 if len(good) else np.nan,
                        )
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterescuestack.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
