"""Hold the compact round baseline fixed, moving only forecast casualty probabilities."""

import numpy as np
import pandas as pd
from crocoiteeuclaserelayread16 import OUT, SPLITS, compare, panel, scopes, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    with (
        np.load(store("grid")) as n,
        np.load(store("control")) as ctrl,
        np.load(store("exchange")) as net,
        np.load(store("pair")) as a,
        np.load(store("time")) as move,
        np.load(store("net")) as pair,
    ):
        r = n["r"]
        y = net["y"]
        for split in SPLITS:
            k = split + "_"
            vals = {"base": ctrl[k + "staticPlus"]}
            for tag in ("vision", "cue", "wrong", "range"):
                change = net[k + tag][:, 1:] - net[k + "access"][:, 1:]
                vals[tag] = (vals["base"] + (change * ctrl[k + "price"]).sum(1)).clip(0, 1)
            loss = {key: ((value - y) ** 2)[:, None] for key, value in vals.items()}
            tests = [("vision", "base"), ("cue", "base"), ("cue", "range"), ("wrong", "cue")]
            for scope, mask in dict(all=r >= 0, start=n["age"] == 32, late=n["age"] >= 1280).items():
                compare(rows, d, r, mask, 0, scope, split, loss, tests, ["win"])
            temporal = {key[len(k) :]: (move[key] - pair["y"][:, [1, 0]]) ** 2 for key in move if key.startswith(k)}
            for scope in ("quiet", "near", "far", "multi"):
                tests = [("recent", "old"), ("recent", "move"), ("both", "old"), ("both", "noStep"), ("both", "noGun")]
                compare(rows, d, r[a["i"]], scopes(a)[scope], 0, scope, split, temporal, tests, ["turn", "align"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaserelayshift.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
