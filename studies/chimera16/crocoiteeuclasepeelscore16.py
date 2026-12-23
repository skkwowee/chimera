"""Three-seed replication and role-specific support contrasts."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import FILE, NAMES, OUT, development, measures, pack, sample, score, units
from crocoiteeuclasefirescore16 import ensemble
from crocoiteeuclaseonsetgun16 import FILE as GUN
from crocoiteeuclaseonsetgun16 import KIT
from crocoiteeuclaseonsetpilot16 import FILE as FIRST
from crocoiteeuclaseonsetready16 import labels
from crocoiteeuclasepeelcover16 import FILE as COVER
from crocoiteeuclasepeelcover16 import MODES
from crocoiteeuclasepeelrefit16 import FILE as REFIT
from crocoiteeuclasepeelrefit16 import GRID
from crocoiteeuclasepeelrefit16 import MODES as CHECK


def predictions(key, kind, g):
    pp = {"combined": ensemble(g, key, ("combined",))["combined"].mean(0)}
    if kind == "refit":
        with np.load(REFIT) as b, np.load(FIRST) as f:
            for mode in CHECK:
                k = key + mode
                pp[mode] = np.stack([f[k], b[k + "177"], b[k + "3207"]]).mean(0)
    else:
        with np.load(COVER) as b:
            pp.update({k: v.mean(0) for k, v in ensemble(b, key, MODES).items()})
    return pp


def evaluate(kind):
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(GUN) as g, np.load(KIT) as kit:
        q = a["q"]
        meta = dict(r=z["r"][a["s"]])
        state = labels(b, kit)
        locked = ~state["loaded"] | (state["wait"] > 16)
        exposed = b["x"][:, :, [59, 65, 71, 77]].any((1, 2))
        backed = (b["x"][:, :, [59, 65, 71, 77]].any(2) & b["x"][:, :, [22, 28, 34, 40]].any(2)).any(1)
        plan = units(meta, q, dict(all=q >= 0, active=a["duels"] > 0))
        actors = units(meta, b["q"], dict(all=b["q"] >= 0, exposed=exposed, locked=locked & exposed, backed=backed))
        truth = a["actual"]
        y = b["y"][:, [2, 1, 0]]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = predictions(key, kind, g)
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
    name = "score" if kind == "refit" else "support"
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclasepeel" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate("refit")
