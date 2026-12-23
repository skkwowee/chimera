"""Translate expected responses into residual win odds. Estimate both
the expected baseline and outcome association on the training fold only."""

import numpy as np
import pandas as pd
from crocoiteonairpair16 import OUT
from crocoiteonairprice16 import design, m, score, units
from crocoitereliefearly16 import FILE, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        key = f["r"] * 64 + f["h"]
        group, j, rid = np.unique(key, return_index=True, return_inverse=True)
        s, h = f["r"][j], f["h"][j]
        u = f["u"][j]
        a = z["x"][s, np.searchsorted(z["off"], h)]
        live = a[:, :, 5] > 0
        rays = z["view"][s, np.searchsorted(z["hs"], h), :, :, None]
        sign = np.where(u < 5, 1.0, -1.0)
        x = design(d, z, s, h, a, live, rays)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        y = d.win.to_numpy()[z["r"][s]].astype(float)
        plan = units(dict(r=ids), r, dict(all=h >= 0, onset=h == 0, late=h == 32, down=f["down"][j]))

        def pool(v):
            mat = np.column_stack([np.bincount(rid, weights=w) for w in v.T])
            mat[:, 4] /= np.bincount(rid)
            return mat * sign[:, None]

        target = pool(f["y"])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {k: pool(f[split + "_" + k]) for k in ("full", "peer", "current", "mute")}
            base = np.zeros(len(s))
            delta = {name: np.zeros_like(target) for name in bank}
            for train, test in zip(tr[:, s], te[:, s], strict=True):
                xx, st = m.transform(x, train)
                xt = st(x[test])
                base[test] = xt @ m.logistic(xx, y[train], penalty=120)
                coef = m.logistic(np.c_[xx, 4 * target[train]], y[train], penalty=120)[-6:] * 4
                expected = xt @ np.linalg.solve(xx.T @ xx + np.eye(xx.shape[1]) * 1.0, xx.T @ target[train])
                for name, p in bank.items():
                    delta[name][test] = (p[test] - expected) * coef
            for panel, cols in dict(all=[0, 1, 2, 3, 4, 5], trade=[2], casualty=[1, 3, 4]).items():
                err = {"direct": ((m.expit(base) - y) ** 2)[:, None]}
                for name, v in delta.items():
                    change = v[:, cols].sum(1)
                    err[name] = ((m.expit(base + change) - y) ** 2)[:, None]
                score(rows, d, plan, split, panel, err, ["win"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitereliefwin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
