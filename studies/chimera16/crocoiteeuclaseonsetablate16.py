"""Single seed controls. Positive changes favor the combined state."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import FILE, NAMES, OUT, development, measures, pack, sample, score, units
from crocoiteeuclasefirenet16 import FILE as BASE
from crocoiteeuclaseonsetgun16 import FILE as GUN
from crocoiteeuclaseonsetpilot16 import FILE as PILOT
from crocoiteeuclaseonsetpilot16 import GRID, MODES


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GUN) as g, np.load(PILOT) as f, np.load(GRID) as b, np.load(BASE) as prior:
        q = a["q"]
        meta = dict(r=z["r"][a["s"]])
        plan = units(meta, q, dict(all=q >= 0, active=a["duels"] > 0))
        actors = units(meta, b["q"], dict(all=b["q"] >= 0))
        truth = a["actual"]
        y = b["y"][:, [2, 1, 0]]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k: f[key + k] for k in MODES}
            pp.update(combined=g[key + "combined7731"], baseline=prior[key + "noshot7731"])
            score(
                rows,
                d,
                actors,
                split,
                "individual",
                {k: (w - y) ** 2 for k, w in pp.items()},
                ["fraction", "dead", "kill"],
                "combined",
            )
            loss = {
                k: measures(truth, pack(a, w[:, 0]), a["project"], a[key + "combat"], a["win"]) for k, w in pp.items()
            }
            score(rows, d, plan, split, "team", loss, NAMES, "combined")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseonsetablate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
