"""Does weapon state improve readiness forecasts within the same risk sets?
Price only expected one-second HP changes at the live decision."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancereconcile16 import SIDE, allocate
from crocoiteeuclasefirescore16 import FILE, NET, OUT, development, ensemble, pack, sample, score, units
from crocoiteeuclaseonsetgun16 import FILE as GUN
from crocoiteeuclaseonsetgun16 import MODES
from crocoiteeuclaseonsetready16 import GRID, KIT, labels, strata
from scipy.special import expit


def forecasts(a, f, g, key):
    pred = {k: v.mean(0) for k, v in ensemble(g, key, MODES).items()}
    pred["noshot"] = ensemble(f, key, ("noshot",))["noshot"].mean(0)
    pred["mix"] = (pred["noshot"] + pred["combined"]) / 2
    pred["clock"] = (pred["timer"] + pred["combined"]) / 2
    return pred


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(NET) as f, np.load(GUN) as g, np.load(KIT) as kit:
        q = a["q"]
        meta = dict(r=z["r"][a["s"]])
        grp = units(meta, q, dict(all=q >= 0, active=a["duels"] > 0))
        v = labels(b, kit)
        masks = strata(v)
        mask = {k: masks[k] for k in ("ready", "long", "changed", "spray", "scoped", "slowed")}
        mask.update(exposed=v["seen"], mutual=v["seen"] & v["view"])
        actors = units(meta, b["q"], mask)
        truth = a["actual"]
        hp = a["hp"]
        win = a["win"]
        y = b["y"][:, [2, 1, 0]]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pred = forecasts(a, f, g, key)
            score(
                rows,
                d,
                actors,
                split,
                "actor",
                {k: (w - y) ** 2 for k, w in pred.items() if k in ("timer", "combined", "spray", "noshot", "type")},
                ["fraction", "dead", "kill"],
                "noshot",
            )
            prior = pack(a, a[key + "base"].mean(0)[:, 0])
            pp = {k: pack(a, x[:, 0]) for k, x in pred.items()}
            for mode in ("combined", "timer", "noshot", "mix"):
                pp[mode + "_project"] = allocate(hp, prior, pp[mode])
            pp["zero"] = truth * 0
            base = a[key + "combat"]
            cost = {}
            for k, x in pp.items():
                move = x @ SIDE
                err = truth - x
                cost[k] = np.c_[
                    (err @ SIDE) ** 2,
                    (err**2).sum(1),
                    (expit(base - move) - win) ** 2,
                    (expit(base - 0.5 * move) - win) ** 2,
                ]
            for ref in ("noshot", "zero"):
                score(
                    rows,
                    d,
                    grp if ref == "noshot" else {"all": grp["all"]},
                    split,
                    ref,
                    cost,
                    ["swing", "actor", "win", "half"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseonsetvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
