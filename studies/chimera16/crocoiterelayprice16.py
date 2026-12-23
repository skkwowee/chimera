"""First helper and duel outcome joint law. Test dependence by refit
and product of identical marginals. Compare pricing on held probabilities.
"""

import numpy as np
import pandas as pd
from crocoitepulsebridge16 import LAW, MARGIN, branch, deaths, m, outcomes, price, setup, updated
from crocoiterelayjoint16 import FILE, development, g, sample, target


def reduce_law(p):
    return np.c_[p[:, 0], p[:, 1:].sum(1)]


def main():
    z = sample()
    d = development()[0]
    b, use, units = setup(z)
    x = updated(d, z)[use]
    y = d.win.to_numpy()[b["r"]].astype(float)
    sign = np.where(b["j"] < 5, 1.0, -1.0)
    code = outcomes(z)
    margin = MARGIN[deaths(z)]
    actual = target(z)
    obs = reduce_law(actual)
    np.testing.assert_allclose(obs, np.eye(10)[code])
    rows = []
    with np.load(FILE) as f, np.load(LAW) as h:
        for k in b:
            for bank in (f, h):
                np.testing.assert_array_equal(bank[k], b[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            cost, direct = price(x, y, margin, cv)
            half = (direct + (h[split + "_full"][:, :11] * cost).sum(1)) / 2
            price10 = branch(x, y, sign, code, 10, cv)
            err = {}
            for mode in ["product"] + [k.removeprefix(split + "_") for k in f.files if k.startswith(split + "_")]:
                p = f[split + "_" + ("full" if mode == "product" else mode)]
                if mode == "product":
                    p = p.sum(2, keepdims=True) * p.sum(1, keepdims=True)
                joint = reduce_law(p)
                v = joint[:, :5] + joint[:, 5:]
                risk = (joint * price10).sum(1)
                err[mode] = np.c_[
                    ((p - actual) ** 2).sum((1, 2)),
                    ((joint - obs) ** 2).sum(1),
                    (joint[:, 5:].sum(1) - (code >= 5)) ** 2,
                    (v[:, 4] - (code % 5 == 4)) ** 2,
                    (v[:, 2] - (code % 5 == 2)) ** 2,
                    (joint[:, 6] - (code == 6)) ** 2,
                    (risk - y) ** 2,
                    ((risk + direct) / 2 - y) ** 2,
                ]
            names = ["joint", "path", "help", "trade", "duel", "saved", "win", "mix"]
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                a = {k: reduce(v) for k, v in err.items()}
                for k, v in a.items():
                    if k != "full":
                        g.summarize(rows, meta, "law", split, scope, k + "_vs_full", names, v, a["full"])
                for k, v in (("direct", direct), ("half", half)):
                    g.summarize(
                        rows,
                        meta,
                        "law",
                        split,
                        scope,
                        k + "_vs_full",
                        ["win", "mix"],
                        reduce(np.repeat(((v - y) ** 2)[:, None], 2, axis=1)),
                        a["full"][:, -2:],
                    )
                if scope == "round":
                    print(split, {k: v.mean(0).round(6).tolist() for k, v in a.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterelayprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
