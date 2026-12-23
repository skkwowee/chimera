"""Price the net distribution of legal paths and compare independent player survival."""

import numpy as np
import pandas as pd
from crocoiteeuclaseembersequence16 import OUT, load_data, losses, score, units
from crocoiteeuclasefoampath16 import store as foam
from crocoiteeuclasejoltside16 import SPLITS, load, store


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    f, _ = load_data()
    groups = units(dict(r=ids), r, dict(all=f["keep"]))
    rows = []
    y = b["win"]
    with np.load(store("direct")) as net, np.load(foam("roster")) as roster:
        for split in SPLITS:
            k = split + "_"
            base = roster["192_" + k + "shape"]
            vals = {"foam": losses(y, base)}
            for key in net:
                if not key.startswith(k):
                    continue
                name = key[len(k) :]
                vals[name] = losses(y, net[key])
                vals[name + "Half"] = losses(y, 0.5 * (base + net[key]))
            for refname in ("foam", "shape_single", "shape_round", "guard_round"):
                score(rows, d, groups, split, "direct", vals, ["win", "log"], refname)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejoltbench.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
