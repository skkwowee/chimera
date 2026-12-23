"""Add phase-dependent numerical advantage to the count table."""

import numpy as np
import pandas as pd
from crocoiteeuclaseagateprice16 import GROUP
from crocoiteeuclasejadeeval16 import MASK, OUT, PRED, SPLITS, load, losses, m, score, terms
from crocoiteeuclasejadescale16 import shift


def main():
    b, z, d, plan = load()
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    lost = b["y"].any(2).reshape(-1, 2, 5).sum(2)
    obs = lost @ [6, 1]
    ix = np.arange(len(lost))
    grid = np.minimum(size[:, None], np.indices((6, 6)).reshape(2, -1).T[None])
    x = terms(size[:, None], grid, b["state"][:, 0, None], "count")
    rem = size[:, None] - grid
    delta = rem[:, :, 0] - rem[:, :, 1]
    total = rem.sum(2)
    lead = np.sign(delta)
    share = delta / (total + 1) ** 0.5
    time = b["state"][:, 0, None]
    terms0 = dict(
        linear=x,
        lead=np.dstack([x, lead]),
        share=np.dstack([x, share]),
        time=np.dstack([x, delta * time]),
        phase=np.dstack([x, lead, share, delta * time, (total - 5) ** 2 / 10]),
        close=np.dstack([x, lead, share, lead * (rem.min(2) == 0)]),
    )
    rows = []
    with np.load(PRED) as f, np.load(MASK) as a:
        n, mask = a["n"], a["m"]
        for split in SPLITS:
            pmf = np.bincount(n * 36 + GROUP[mask], weights=a[split + "_instant"], minlength=len(lost) * 36).reshape(
                -1, 36
            )
            base = f[split + "_base"]
            agate = f[split + "_agate"]
            vals = {}
            for key, q in terms0.items():
                train = q[ix, obs]
                v = np.zeros(len(lost))
                for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                    xx, st = m.transform(b["state"], tr)
                    beta = m.logistic(np.c_[xx, 4 * train[tr]], b["win"][tr], penalty=120)
                    j = xx.shape[1]
                    pred = m.expit((st(b["state"][te]) @ beta[:j])[:, None] + 4 * q[te] @ beta[j:])
                    v[te] = (pred * pmf[te]).sum(1)
                vals[key] = v
                vals[key + "4"] = shift(v, agate, base, 4)
            np.testing.assert_allclose(vals["linear"], base, atol=1e-7)
            costs = {j: losses(b["win"], v) for j, v in vals.items()}
            score(
                rows, d, {"all": plan["all"], "first": plan["first"]}, split, "phase", costs, ["win", "log"], "linear4"
            )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejadephase.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
