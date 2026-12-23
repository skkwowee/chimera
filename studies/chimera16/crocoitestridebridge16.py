"""Use anchored casualty repricing to evaluate the rank-specific model.
Keep direct and casualty slope identical across all source controls."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import board, combat, development, g, m, sample
from crocoiteflashvalue16 import clocks, score, units
from crocoitestrideprice16 import BANK
from crocoitestridethreat16 import FILE


def main():
    d = development()[0]
    z = sample()
    s, h, x, live, rays = board(z)
    b, r, masks = clocks(z, s, h)
    plan = units(b, r, {k: masks[k] for k in ("all", "later", "last")})
    design = combat(d, z, s, h, x, live, rays)
    y = d.win.to_numpy()[z["r"][s]].astype(float)
    start = np.searchsorted(s, s)
    lead = live[:, :5].sum(1) - live[:, 5:].sum(1)
    change = lead - lead[start]
    rows = []
    with np.load(FILE) as f, np.load(BANK) as bank:
        np.testing.assert_array_equal(f["s"], s)
        np.testing.assert_array_equal(f["h"], h)
        q, u = f["q"], f["u"]
        sign = np.where(u < 5, -1.0, 1.0)

        def margin(v):
            return np.bincount(q, weights=sign * v, minlength=len(s))

        truth = margin(f["y"][:, 0])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            base = bank[split + "_prior"]
            direct = bank[split + "_direct"]
            slope = np.zeros(len(s))
            for train, test in zip(tr[:, s], te[:, s], strict=True):
                mat, _ = m.transform(design, train)
                slope[test] = 4 * m.logistic(np.c_[mat, 4 * truth[train]], y[train], penalty=120)[-1]
            pred = {k: bank[split + "_" + k] for k in ("prior", "direct", "shrink", "fixed", "previous", "rolling")}
            for mode in ("full", "direct", "none", "wrong", "rank1", "quick", "sum"):
                v = f[split + "_" + ("full" if mode in ("rank1", "quick", "sum") else mode)]
                col = v[:, 7:].sum(1).clip(0, 1) if mode == "sum" else v[:, dict(rank1=7, quick=4).get(mode, 0)]
                risk = margin(col)
                odds = np.exp(slope * (change + risk - risk[start]))
                p = base * odds / (1 - base + base * odds)
                pred["risk_" + mode] = (p + direct) / 2
            loss = {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}
            score(rows, d, plan, split, "rank", loss, ["win"], "risk_full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitestridebridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
