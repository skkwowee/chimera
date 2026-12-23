"""Round-weighted individual casualty and signed team margin errors, excluding dead slots."""

import numpy as np
import pandas as pd
from crocoiteeuclasedriftscore16 import OUT, score, units
from crocoiteeuclasedriftslot16 import MODES, SPLITS, load, store


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(store("slot")) as net, np.load(store("clock")) as c, np.load(store("live")) as direct:
        for delay in (96, 192, 320):
            k = str(delay) + "_"
            i, j, y = net[k + "row"], net[k + "slot"], net[k + "y"]
            groups = units(dict(r=ids), r[i], dict(player=i >= 0))
            keep = c[k + "live"] & np.isin(np.arange(len(r)), i)
            aggregate = units(dict(r=ids), r, dict(team=keep))
            sign = np.where(j < 5, -1, 1)

            def margin(p, idx=i, s=sign):
                return np.column_stack([np.bincount(idx, weights=s * q, minlength=len(r)) for q in p[:, 1:].T])

            actual = c[k + "net"][:, :2]
            print(delay, keep.sum(), (actual[keep] != margin(y)[keep]).sum())
            for split in SPLITS:
                values = {}
                team = {}
                for name in MODES:
                    p = net[k + split + "_" + name]
                    values[name] = (p - y) ** 2
                    team[name] = (margin(p) - actual) ** 2
                team["direct"] = (direct[k + split + "_flags"][:, 1:3] - actual) ** 2
                for name in ("all", "response"):
                    score(rows, d, groups, split, str(delay), values, ["half", "short", "three"], name)
                score(rows, d, aggregate, split, str(delay), team, ["short", "three"], "all")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasedriftslotcost.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
