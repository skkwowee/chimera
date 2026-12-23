"""Compare per-slot Brier loss and signed team losses over identical live rosters."""

import numpy as np
import pandas as pd
from crocoiteeuclasedriftscore16 import score, units
from crocoiteeuclaseemberhazard16 import OUT, SPLITS, TIMES, drift, load, store


def predictions(net, hazard, aligned, k, split):
    key = k + split + "_"
    p = hazard[split + "_" + k + "response"]
    yield "hazard", p
    yield "ridge", net[key + "response"]
    if k == "192_":
        for name in ("all", "wrong"):
            yield name, hazard[split + "_" + k + name]
    for name in ("direct", "total", "react"):
        for kind in ("count", "signed"):
            v = aligned[key + name + "_" + kind]
            yield name + "_" + kind, v
            if name == "direct":
                yield kind + "_half", (v + p) * 0.5


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with (
        np.load(drift("slot")) as net,
        np.load(store("team")) as team,
        np.load(store("hazard")) as hazard,
        np.load(store("align")) as aligned,
    ):
        for delay in TIMES:
            k = str(delay) + "_"
            i, j, y = net[k + "row"], net[k + "slot"], net[k + "y"]
            groups = units(dict(r=ids), r[i], dict(player=i >= 0))
            aggregate = units(dict(r=ids), r, dict(team=np.isin(np.arange(len(r)), i)))
            actual = team[k + "y"]
            for split in SPLITS:
                vals = {}
                costs = {}
                for name, p in predictions(net, hazard, aligned, k, split):
                    if name != "ridge":
                        assert (np.diff(p, axis=1) >= -1e-12).all()
                    vals[name] = (p - y) ** 2
                    mass = np.zeros_like(actual)
                    np.add.at(mass, (i, j // 5), p)
                    err = mass - actual
                    costs[name] = np.c_[(err[:, 1] - err[:, 0]) ** 2, (err.sum(1)) ** 2]
                for ref in ("hazard", "ridge"):
                    score(rows, d, groups, split, str(delay), vals, ["half", "short", "three"], ref)
                    score(
                        rows,
                        d,
                        aggregate,
                        split,
                        str(delay),
                        costs,
                        ["half", "short", "three", "totalhalf", "totalshort", "totalthree"],
                        ref,
                    )
            print(delay)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseemberscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
