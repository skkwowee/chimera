"""Integrate the outcome link over 32 by 32 survivor sets.
At frozen locations, remove dead players, recompute HP and access.
The training conditional uses actual losses. At test integrate over
held forecasts only. The wrong-player control permutes the resources
of living players within side after impact. No scenario is pruned.
"""

import numpy as np
import pandas as pd
from crocoitebranchnet16 import BITS
from crocoitebranchscore16 import FILE, at, designs, g, load, m, slices
from crocoiteonsetnet16 import rotate
from seleniteview16 import approach


def resources(d, z):
    a = at(z, -1)
    n = len(a)
    q = np.arange(n)
    j = z["j"]
    hp = a[:, :, 5] / 100
    hp[q, j] = (hp[q, j] - z["dmg"] / 100).clip(0)
    live = (hp > 0) & z["live"]
    site = approach(d, dict(r=z["r"], x=a[:, None].repeat(2, 1), live=live))[:, :, :, 0]
    order = np.argsort(-site[:, :5].sum(1), axis=1, kind="stable")
    reach = np.take_along_axis(site, order[:, None], axis=2)
    resources = (
        np.concatenate(
            [np.stack([live, hp, a[:, :, 7] / 4500, (a[:, :, 6] > 0) * hp], 2), reach, hp[:, :, None] * reach], 2
        )
        * live[:, :, None]
    )
    peer = rotate(live)
    alt = resources[q[:, None], peer] * live[:, :, None]

    def table(v):
        out = []
        for side in (0, 1):
            w = v[:, 5 * side : 5 * (side + 1)]
            h = 1 - BITS[:32, :5]
            total = np.einsum("nuc,ku->nkc", w, h, optimize=True)
            peak = (w[:, None, :, 4:6] * h[None, :, :, None]).max(2)
            out.append(np.concatenate([total, peak, total[:, :, [0]] == 0], 2))
        return out

    return table(resources), table(alt)


def integrate(x, y, code, cv, prob, tab, wrong):
    q = np.arange(len(y))
    lt, lc = tab
    wt, wc = wrong
    diff = lt[q, code % 32] - lc[q, code // 32]
    designs = {
        "count": [0],
        "end": [0, 10],
        "health": [0, 1, 2, 3, 10],
        "site": [0, 4, 5, 6, 7, 8, 9, 10],
        "all": list(range(11)),
    }
    out = {k: np.zeros(len(y)) for k in [*designs, "direct", "wrong", "independent"]}
    for tr, te in zip(*cv, strict=True):
        train, st = m.transform(x, tr)
        test = st(x[te])
        out["direct"][te] = m.expit(test @ m.logistic(train, y[tr], penalty=120))
        n = train.shape[1]
        for k, ix in designs.items():
            f = diff[:, ix]
            coef = m.logistic(np.c_[train, 2 * f[tr]], y[tr], penalty=120)
            base = test @ coef[:n]
            b = np.zeros(11)
            b[ix] = 2 * coef[n:]
            for name, t, c in [(k, lt, lc)] + ([("wrong", wt, wc)] if k == "all" else []):
                p = m.expit(base[:, None, None] + (t[te] @ b)[:, None, :] - (c[te] @ b)[:, :, None])
                out[name][te] = (p * prob["joint"][te]).sum((1, 2))
                if name == "all":
                    out["independent"][te] = (p * prob["independent"][te]).sum((1, 2))
    return out


def main():
    d, z, code = load()
    y = d.win.to_numpy()[z["r"]].astype(float)
    x = designs(d, z)["surviving"]
    tab, wrong = resources(d, z)
    units = slices(z)
    rows = []
    with np.load(FILE) as f:
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = {k: f[split + "_" + k].reshape(-1, 32, 32) for k in ("joint", "independent")}
            scores = integrate(x, y, code, cv, p, tab, wrong)
            for scope, (r, reduce) in units.items():
                err = {k: reduce(((v - y) ** 2)[:, None]) for k, v in scores.items()}
                for k, v in err.items():
                    if k != "all":
                        g.summarize(
                            rows,
                            d.iloc[r].reset_index(drop=True),
                            "price",
                            split,
                            scope,
                            k + "_vs_all",
                            ["win"],
                            v,
                            err["all"],
                        )
                if scope == "round":
                    print(split, {k: round(float(v.mean()), 6) for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebranchprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
