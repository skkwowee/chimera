"""Evaluate joint kill and return-death probabilities unconditionally.
Given-kill diagnostics never filter the forecasting sample."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelistscore16 import FILE, GRID, OUT, development, losses, sample, score, units
from crocoiteeuclaseduelisttrade16 import FILE as TRADE
from crocoiteeuclaseduelisttrade16 import MODES, g


def risks(f, key, rate):
    pp = {k: f[key + k] for k in MODES}
    for mode in ("full", "seven", "branch"):
        vals = pp[mode]
        fixed = vals.copy()
        fixed[:, 6] = rate * vals[:, 2]
        fixed[:, 5] = (1 - rate) * vals[:, 2]
        pp[mode + "_fixed"] = fixed
        if mode == "branch":
            continue
        linked = vals.copy()
        linked[:, 5:7] *= vals[:, 2, None] / vals[:, 5:7].sum(1, keepdims=True).clip(1e-10)
        pp[mode + "_linked"] = linked
    return pp


def rates(z, d, b, y):
    i = b["s"][b["q"]]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = np.zeros(len(i))
        for a, c in zip(tr[:, i], te[:, i], strict=True):
            assert not np.any(a & c)
            p[c] = (1 + y[a, 6].sum()) / (5 + y[a, 2].sum())
        yield split, p


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(GRID) as b, np.load(TRADE) as f:
        y = f["y"]
        q = b["q"]
        meta = dict(r=z["r"][a["s"]])
        multi = a["size"][b["t"], b["u"]] >= 3
        active = a["size"][b["t"], b["u"]] >= 2
        units_all = units(meta, q, dict(all=q >= 0, active=active, multi=multi))
        known = units(meta, q, dict(kill=y[:, 2] > 0))
        team = units(meta, a["q"], dict(all=a["q"] >= 0))
        for split, rate in rates(z, d, b, y):
            key = split + "_"
            pp = risks(f, key, rate)
            costs = {k: (v[:, [2, 5, 6]] - y[:, [2, 5, 6]]) ** 2 for k, v in pp.items()}
            cond = {k: ((v[:, 6] / v[:, 5:7].sum(1).clip(1e-10) - y[:, 6]) ** 2)[:, None] for k, v in pp.items()}
            for ref, others in dict(
                full=list(pp), branch=["seven", "branch_fixed", "free", "seven_linked"], seven=["plain", "seven_fixed"]
            ).items():
                keys = dict.fromkeys([ref, *others])
                score(
                    rows, d, units_all, split, "sequence", {k: costs[k] for k in keys}, ["kill", "secure", "trade"], ref
                )
                score(rows, d, known, split, "given", {k: cond[k] for k in keys}, ["conditional"], ref)
            _, loss = losses(a, b, key, {k: pp[k][:, :3] for k in MODES})
            score(rows, d, team, split, "price", {k: v[:, [0, 7]] for k, v in loss.items()}, ["swing", "win"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelistreturn.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
