"""Test timing and source identity of demo cues in conditional trade forecasts."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelistreturn16 import FILE, GRID, OUT, TRADE, development, losses, sample, score, units
from crocoiteeuclaseechocue16 import FILE as CUE
from crocoiteeuclaseechocue16 import MODES


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(TRADE) as p, np.load(CUE) as f:
        y = p["y"]
        q = b["q"]
        meta = dict(r=z["r"][a["s"]])
        x = b["x"]
        ok = b["live"]
        step = (x[:, :, [11, 12, 52, 53]] > 0).any(2) & ok
        fire = (x[:, :, [8, 9, 49, 50]] > 0).any(2) & ok
        active = (x[:, :, [18, 59, 24, 65, 30, 71, 36, 77]] > 0).any(2) & ok
        plan = units(meta, q, dict(all=q >= 0, steps=(step & active).any(1), shots=(fire & active).any(1)))
        team = units(meta, a["q"], dict(all=a["q"] >= 0))
        known = units(meta, q, dict(kill=y[:, 2] > 0))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k: f[key + k] for k in MODES}
            pp["clean"] = p[key + "branch"]
            _, teamloss = losses(a, b, key, {k: v[:, :3] for k, v in pp.items()})
            for ref, others in dict(clean=MODES, rich=["rotate", "old", "foot"]).items():
                keys = dict.fromkeys([ref, *others])
                loss = {k: (pp[k][:, [1, 2, 6]] - y[:, [1, 2, 6]]) ** 2 for k in keys}
                score(rows, d, plan, split, "sequence", loss, ["dead", "kill", "trade"], ref)
                cond = {k: ((pp[k][:, 6] / pp[k][:, 2].clip(1e-9) - y[:, 6]) ** 2)[:, None] for k in keys}
                score(rows, d, known, split, "given", cond, ["conditional"], ref)
                score(rows, d, team, split, "team", {k: teamloss[k][:, [0, 7]] for k in keys}, ["swing", "win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseecholisten.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
