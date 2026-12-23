"""Separate easy sight and proximity cues from conditional attribution."""

import numpy as np
import pandas as pd
from crocoiteeuclasefeldsparanswer16 import FILE, OUT, SPLITS, costs, data, load, predict, score, units
from crocoiteeuclaselapisisolate16 import m
from crocoitefeednet16 import degrees
from scipy.optimize import minimize


def fit(x, y, live, train, test):
    def probs(w, ii):
        v = (x[ii] @ w).clip(-35, 35)
        e = np.exp(v) * live[ii]
        return e / (1 + e.sum(1, keepdims=True))

    a = x[train]

    def fun(w):
        p = probs(w, train)
        yy = y[train]
        loss = -(yy * np.log(p.clip(1e-18))).sum() - ((1 - yy.sum(1)) * np.log((1 - p.sum(1)).clip(1e-18))).sum()
        return loss + 2 * w @ w, np.einsum("ij,ijk->k", p - yy, a) + 4 * w

    res = minimize(fun, np.zeros(x.shape[-1]), method="L-BFGS-B", jac=True, options=dict(maxiter=100))
    assert res.success, res.message
    return probs(res.x, test)


def main():
    b, z, d, plan = load()
    n, k, y, good, reply, lag, cuts, ids, r, t = data(b, z)
    s = b["s"]
    u = z["x"][s, 4]
    j = (1 - k[:, None] // 5) * 5 + np.arange(5)
    live = b["mask"][n, k]
    dist = np.linalg.norm(u[n[:, None], j, :3] - u[n, k, None, :3], axis=-1)
    aim = degrees(u)[n[:, None], j, k[:, None]]
    clear = u[n[:, None], j, 14] <= 0
    ray = z["view"][s, 3][n[:, None], j, k[:, None]] & clear
    cone = live & ray & (aim <= 55)
    gap = cone.sum(1)
    multi = reply & (live.sum(1) > 1)
    slices = units(
        dict(r=ids), r, dict(multi=multi, blind=multi & (gap == 0), single=multi & (gap == 1), choice=multi & (gap > 1))
    )
    print([(i, int((multi & (gap == i)).sum())) for i in range(6)])
    near = np.exp(-dist / 600) * live
    ready = np.exp(-aim / 25) * live
    x = np.stack(
        [
            np.ones_like(dist),
            near,
            ready,
            clear,
            ray,
            cone,
            ray * ready,
            near * ready,
            near * ray,
            np.exp(-aim / 5) * ray,
        ],
        2,
    )
    rows = []
    with np.load(FILE) as a:
        for split in SPLITS:
            direct = np.zeros_like(y)
            win = b["win"]
            alpha = np.zeros(len(n))
            beta = alpha.copy()
            plain = alpha.copy()
            for train, test in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                use = train & good
                direct[test] = fit(x, y, live, use, test)
                xx, st = m.transform(b["state"], use)
                xt = st(b["state"][test])
                plain[test] = m.expit(xt @ m.logistic(xx, win[use], penalty=120))
                sign = np.where(k < 5, -1.0, 1.0)
                w = m.logistic(np.c_[xx, 3 * sign[use] * reply[use]], win[use], penalty=120)
                alpha[test] = m.expit(xt @ w[:-1])
                beta[test] = m.expit(xt @ w[:-1] + 3 * sign[test] * w[-1])
            models = dict(direct=direct)
            for mode in ("cover", "react", "wrong", "pad"):
                for kind, p in predict(a, split + "_" + mode, n, k).items():
                    models[mode + kind] = p
            val = {name: costs(p, y) for name, p in models.items()}
            price = {name: ((alpha + (beta - alpha) * p.sum(1) - win) ** 2)[:, None] for name, p in models.items()}
            price["state"] = ((plain - win) ** 2)[:, None]
            for name, p in dict(
                near=near, ready=ready, sight=ready * ray + 0.01 * near, uniform=live.astype(float)
            ).items():
                val[name] = costs(p, y)
            score(
                rows,
                d,
                slices,
                split,
                "who",
                {k: v[:, 2:] for k, v in val.items()},
                ["who", "log", "accuracy"],
                "direct",
            )
            score(
                rows,
                d,
                {"clear": cuts["clear"]},
                split,
                "next",
                {k: v[:, :2] for k, v in val.items() if k in models},
                ["binary", "link"],
                "direct",
            )
            score(rows, d, {"clear": cuts["clear"]}, split, "price", price, ["win"], "state")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefeldspardirect.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
