"""Factorial tests on the held combat readout."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import FILE, NAMES, OUT, development, measures, pack, sample, score, units
from crocoiteeuclaseclockplayer16 import FILE as NET
from crocoiteeuclaseclockplayer16 import GRID, MODES
from crocoiteeuclasefirescore16 import ensemble
from crocoiteeuclaseonsetgun16 import FILE as GUN


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(GUN) as g, np.load(NET) as net:
        q = a["q"]
        meta = dict(r=z["r"][a["s"]])
        exposed = b["x"][:, :, [59, 65, 71, 77]].any((1, 2))
        cues = b["x"][:, :, [8, 9, 11, 12, 14, 15, 49, 50, 52, 53, 55, 56]].any((1, 2))
        plan = units(meta, q, dict(all=q >= 0, active=a["duels"] > 0))
        actors = units(meta, b["q"], dict(all=b["q"] >= 0, exposed=exposed, cues=cues & exposed))
        truth = a["actual"]
        y = b["y"][:, [2, 1, 0]]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k: v.mean(0) for k, v in ensemble(net, key, MODES).items()}
            pp["combined"] = ensemble(g, key, ("combined",))["combined"].mean(0)
            pp["blend"] = (pp["combined"] + pp["both"]) / 2
            ind = {k: (w - y) ** 2 for k, w in pp.items()}
            loss = {
                k: measures(truth, pack(a, w[:, 0]), a["project"], a[key + "combat"], a["win"]) for k, w in pp.items()
            }
            for ref, keys in (
                ("both", list(pp)),
                ("pad", ["history", "timing", "both", "combined"]),
                ("combined", ["blend", "history", "aim", "sound"]),
            ):
                score(
                    rows,
                    d,
                    actors,
                    split,
                    "individual",
                    {k: ind[k] for k in dict.fromkeys([ref, *keys])},
                    ["fraction", "dead", "kill"],
                    ref,
                )
                score(rows, d, plan, split, "team", {k: loss[k] for k in dict.fromkeys([ref, *keys])}, NAMES, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseclockvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
