"""Inspect per-seed contrasts behind the three-model averages."""

import numpy as np
import pandas as pd
from crocoiteeuclaseclockplayer16 import SEEDS
from crocoiteeuclaseclockvalue16 import FILE, GUN, NET, OUT, development, ensemble, measures, pack, sample, score, units


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GUN) as g, np.load(NET) as net:
        q = a["q"]
        plan = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0))
        truth = a["actual"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = ensemble(net, key, ("mute", "both", "aim", "history", "pad"))
            pp["combined"] = ensemble(g, key, ("combined",))["combined"]
            for j, name in enumerate([*SEEDS, "avg"]):
                costs = {}
                for k, v in pp.items():
                    w = v.mean(0) if name == "avg" else v[j]
                    costs[k] = measures(truth, pack(a, w[:, 0]), a["project"], a[key + "combat"], a["win"])[
                        :, [0, 2, 7]
                    ]
                score(rows, d, plan, split, str(name), costs, ["swing", "actor", "win"], "combined")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseclockseed.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
