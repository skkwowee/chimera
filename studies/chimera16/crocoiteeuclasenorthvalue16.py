"""Score lane substitution through legal casualty probabilities and identity swaps."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import OUT, score, units
from crocoiteeuclasenorthnet16 import SPLITS, panel, store
from crocoiteeuclasenorthreplace16 import merit


def main():
    b, z, d, q, base, keep, site, plant = panel()
    ids, r = np.unique(z["r"][b["s"][q]], return_inverse=True)
    with np.load(store("nav")) as a:
        n = a["live"].reshape(-1, 2, 5).sum(2)
        blocked = a["raw"][:, :5, :, :, 5:].any((1, 2, 3, 4)) == 0
    g = units(dict(r=ids), r, dict(all=keep))
    sub = units(
        dict(r=ids),
        r,
        dict(equalBlocked=keep & blocked & (n[:, 0] == n[:, 1]), other=keep & ~(blocked & (n[:, 0] == n[:, 1]))),
    )
    rows = []
    with (
        np.load(store("price")) as price,
        np.load(merit("factor")) as a,
        np.load(merit("price")) as old,
        np.load(store("net")) as net,
    ):
        real = old["actual"]
        print((keep & blocked & (n[:, 0] == n[:, 1])).sum())
        for split in SPLITS:
            k = split + "_"
            vals = {}
            delta = {}
            for name in ("flat", "current", "site", "nav", "line", "other", "wrong", "shot", "reach", "shuffle"):
                prob = np.stack([price[k + name + "_" + key] for key in ("win", "plant")], 2)
                target = np.c_[b["win"][q], plant <= 768]

                def loss(x, target=target):
                    return (target - x) ** 2

                vals[name + "Reveal"] = loss(prob[np.arange(len(q)), real])
                for tag in ("teams", "full"):
                    vals[name + tag] = loss((prob * a[k + tag + "_mass"][:, :, None]).sum(1))
                delta[name] = vals[name + "full"] - vals[name + "teams"]
            delta["zero"] = np.zeros_like(delta["flat"])
            vals["direct"] = loss(net[k + "base"][:, :2])
            vals["guard"] = loss(net[k + "guard"][:, :2])
            for ref in ("flatfull", "navfull", "currentReveal"):
                score(rows, d, g, split, "price", vals, ["win", "plant"], ref)
            score(rows, d, g, split, "identity", delta, ["win", "plant"], "zero")
            score(
                rows,
                d,
                sub,
                split,
                "block",
                {k: vals[k] for k in ("navfull", "wrongfull", "shufflefull", "sitefull", "otherfull")},
                ["win", "plant"],
                "navfull",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenorthvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
