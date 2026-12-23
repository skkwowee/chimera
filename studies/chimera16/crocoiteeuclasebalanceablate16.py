"""Individual, team and outcome diagnostics under matched controls."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancecue16 import FILE as CUE
from crocoiteeuclasebalancecue16 import GRID, MODES
from crocoiteeuclasebalancefixed16 import FILE as FIX
from crocoiteeuclasebalancescore16 import FILE, NAMES, OUT, development, measures, pack, sample, score, units


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(CUE) as f, np.load(FIX) as bank, np.load(GRID) as g:
        q = a["q"]
        meta = dict(r=z["r"][a["s"]])
        plan = units(meta, q, dict(all=q >= 0, active=a["duels"] > 0))
        actors = units(meta, g["q"], dict(all=g["q"] >= 0, multi=g["overlap"] >= 2))
        truth = a["actual"]
        y = g["y"][:, [2, 1, 0]]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            np.testing.assert_array_equal(bank[key + "medium7731"], f[key + "full"])
            pp = {k: f[key + k] for k in MODES}
            score(
                rows,
                d,
                actors,
                split,
                "individual",
                {k: (w - y) ** 2 for k, w in pp.items()},
                ["fraction", "dead", "kill"],
                "full",
            )
            loss = {
                k: measures(truth, pack(a, w[:, 0]), a["project"], a[key + "combat"], a["win"]) for k, w in pp.items()
            }
            score(rows, d, plan, split, "team", loss, NAMES, "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebalanceablate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
