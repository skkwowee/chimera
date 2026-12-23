"""Check if casualty integration survives a stronger direct model.
Augment both sides with identical per-team event pressure and duel state.
Use a fixed shrinkage grid and retain every result."""

import numpy as np
import pandas as pd
from crocoiteescrowvalue16 import FILE, OUT, design, development, distribution, g, m, sample, score, units
from crocoiteonairpair16 import degrees, events


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, h, u, q, v, target = [f[k] for k in ("s", "h", "u", "q", "v", "y")]
        a = z["x"][s, np.searchsorted(z["off"], h)]
        live = a[:, :, 5] > 0
        rays = z["view"][s, np.searchsorted(z["hs"], h)]
        x = design(d, z, s, h, a, live, rays[:, :, :, None])
        ids, r = np.unique(z["r"][s], return_inverse=True)
        y = d.win.to_numpy()[z["r"][s]].astype(float)
        plan = units(dict(r=ids), r, dict(all=h >= 0, onset=h == 0, late=h == 32))
        i = z["i"][s]
        idx = np.arange(len(s))
        count = events(z)
        base = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
        aim = rays * np.exp(-degrees(a) / 10) * (a[:, :, 14, None] <= 0)
        extra = []
        for k in ("take", "give", "shot", "step"):
            b = count(k, h[:, None] - 16, h[:, None], base) * live
            extra.extend([b[:, :5].sum(1), b[:, 5:].sum(1), b[idx, u], b[idx, i]])
        for j in (u, i):
            side = np.where(j < 5, 1.0, -1.0)
            extra.extend(
                [
                    side * a[idx, j, 5] / 100,
                    side * a[idx, j, 7] / 4500,
                    side * aim[idx, j].max(1),
                    side * aim[idx, :, j].max(1),
                ]
            )
        enriched = np.column_stack([x, *extra])
        sign = np.where(np.arange(10) < 5, -1.0, 1.0)

        def pack(p):
            out = np.zeros(live.shape)
            out[q, v] = p[:, 0]
            return out

        margin = pack(target) @ sign
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            full = pack(f[split + "_full"])
            pmf = distribution(full)
            basic = distribution(pack(f[split + "_basic"]))
            for penalty in (30, 120, 480):
                basep, anchor, slope = np.zeros((3, len(s)))
                for train, test in zip(tr[:, s], te[:, s], strict=True):
                    xx, st = m.transform(enriched, train)
                    xt = st(enriched[test])
                    basep[test] = m.expit(xt @ m.logistic(xx, y[train], penalty=penalty))
                    beta = m.logistic(np.c_[xx, 4 * margin[train]], y[train], penalty=penalty)
                    anchor[test] = xt @ beta[:-1]
                    slope[test] = beta[-1] * 4
                board = m.expit(anchor[:, None] + slope[:, None] * np.arange(-5, 6))
                mix = (pmf * board).sum(1)
                pred = dict(
                    state=basep,
                    full=mix,
                    basic=(basic * board).sum(1),
                    half=(mix + basep) / 2,
                    point=m.expit(anchor + slope * (full @ sign)),
                )
                err = {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}
                score(rows, d, plan, split, "pressure" + str(penalty), err, ["win"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteescrowstress.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
