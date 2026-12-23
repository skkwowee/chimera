"""Score propagated player probabilities against direct side forecasts."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclasejointlaw16 import FILE, TEAM, events
from crocoiteeuclasejointteam16 import NAMES, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(TEAM) as b:
        y = b["y"][:, :9]
        q = np.repeat(a["q"], 4)
        site = b["before"]
        groups = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, contest=site[:, 4], empty=~site[:, 0]))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: events(a[k].astype(float)) for k in a.files if k.startswith(key)}
            for mode in ("full", "direct", "still", "no_ray", "repeat"):
                p = b[key + mode].astype(float)
                pp["team_" + mode] = p[:, :9]
                pp["change_" + mode] = np.where(site, 1 - p[:, 10:], p[:, 10:])
            pp["mix"] = 0.5 * (pp["team_full"] + pp["flip"])
            pp["multi"] = 0.5 * (pp["team_full"] + pp["team_repeat"])
            costs = {k: (v - y) ** 2 for k, v in pp.items()}
            score(rows, d, groups, split, "event", costs, NAMES[:9], "flip")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejointscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
