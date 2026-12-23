"""Separate effects of actor, rival and teammate histories."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancefixed16 import FILE as FIX
from crocoiteeuclasebalancescore16 import FILE, NAMES, OUT, development, measures, pack, sample, score, units
from crocoiteeuclasefirenet16 import FILE as NET
from crocoiteeuclasefirenet16 import GRID, MODES, SEEDS


def ensemble(f, key, modes):
    return {k: np.stack([f[key + k + str(seed)] for seed in SEEDS]) for k in modes}


def evaluate(label, extra=None, modes=(), ref="full"):
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(NET) as f, np.load(FIX) as bank, np.load(GRID) as g:
        q = a["q"]
        meta = dict(r=z["r"][a["s"]])
        plan = units(meta, q, dict(all=q >= 0, active=a["duels"] > 0, quiet=a["duels"] == 0))
        actors = units(meta, g["q"], dict(all=g["q"] >= 0, multi=g["overlap"] >= 2))
        truth = a["actual"]
        y = g["y"][:, [2, 1, 0]]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = ensemble(f, key, MODES if not extra else ("full", "noshot"))
            if extra:
                with np.load(extra) as b:
                    pp.update(ensemble(b, key, modes))
            for seed in SEEDS:
                np.testing.assert_array_equal(bank[key + "medium" + str(seed)], f[key + "full" + str(seed)])
            avg = {k: v.mean(0) for k, v in pp.items()}
            score(
                rows,
                d,
                actors,
                split,
                "individual",
                {k: (w - y) ** 2 for k, w in avg.items()},
                ["fraction", "dead", "kill"],
                ref,
            )

            def costs(table, key=key):
                return {
                    k: measures(truth, pack(a, w[:, 0]), a["project"], a[key + "combat"], a["win"])
                    for k, w in table.items()
                }

            score(rows, d, plan, split, "team", costs(avg), NAMES, ref)
            for i, seed in enumerate(SEEDS):
                byseed = costs({k: v[i] for k, v in pp.items()})
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    str(seed),
                    {k: v[:, [0, 2, 7]] for k, v in byseed.items()},
                    ["swing", "actor", "win"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclasefire" + label + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate("score")
