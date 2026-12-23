"""Lock first-event mass to Opal for all continuation alternatives.
Actual first edges select rows only in the descriptive conditional panel."""

import numpy as np
import pandas as pd
from crocoiteberylbranch16 import FILE, development, sample
from crocoiteberylnet16 import FILE as NET
from crocoitegarnetprice16 import TABLE, price
from crocoiteopalpeek16 import FILE as PEEK
from crocoitepinchscore16 import OUT, project, score, truth, units


def candidates(f, b, net, split):
    key = split + "_"
    base = b[key + "split"].astype(float)
    edge = base[:, 52:].reshape(-1, 50, 6)
    mass = edge.sum(2)
    i, e = f["i"], f["e"]

    def combine(prob):
        raw = base.copy()
        joint = np.zeros_like(edge)
        joint[i, e] = prob * mass[i, e, None]
        raw[:, 52:] = joint.reshape(len(mass), -1)
        return raw

    pred = {k[len(key) :]: combine(f[k]) for k in f.files if k.startswith(key)}
    ref = net[key + "project"].astype(float)[:, 52:].reshape(-1, 50, 6)[i, e]
    pred["shared"] = combine(ref / ref.sum(1, keepdims=True).clip(1e-18))
    pred["opal"] = base
    pred["mix"] = (base + pred["project"]) / 2
    pred["hybrid"] = (pred["shared"] + pred["project"]) / 2
    return pred


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(PEEK) as b, np.load(NET) as net, np.load(TABLE) as bank:
        s = b["s"]
        ix = np.searchsorted(bank["s"], s)
        for h in (net["s"], f["s"], bank["s"][ix]):
            np.testing.assert_array_equal(s, h)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        observed = b["firstedge"] < 50
        plan = units(
            dict(r=ids),
            r,
            dict(all=s >= 0, clear=z["view"][s, 7].any((1, 2)), event=observed, fast=observed & (b["lag"] <= 32)),
        )
        y = truth(b)
        branch = np.eye(6)[b["branch"]]
        same = b["branch"] >= 4
        for split in ("strict", "teams", "maps"):
            costs = {}
            diag = {}
            for name, val in candidates(f, b, net, split).items():
                p = project(val, b["feed"])
                joint = val[:, 52:].reshape(-1, 50, 6)
                sel = joint[np.arange(len(s)), b["firstedge"].clip(max=49)]
                prob = sel / sel.sum(1, keepdims=True).clip(1e-18)
                diag[name] = np.c_[
                    ((prob - branch) ** 2).sum(1),
                    (prob[:, 1] - branch[:, 1]) ** 2,
                    -np.log((prob * branch).sum(1).clip(1e-12)),
                ]
                value = price(bank[split][ix], p["path"], bank["illegal"][ix])
                costs[name] = np.c_[
                    (p["trade"] - y["trade"]) ** 2,
                    (p["repeat"] - y["repeat"]) ** 2,
                    (joint[:, :, 4:].sum((1, 2)) - same) ** 2,
                    (joint[:, :, 1:].sum((1, 2)) - (b["branch"] > 0)) ** 2,
                    ((p["path"] - y["path"]) ** 2).sum(1),
                    (value - bank["y"][ix]) ** 2,
                ]
            for ref in ("project", "opal"):
                score(
                    rows,
                    d,
                    {k: plan[k] for k in ("event", "fast")},
                    split,
                    "conditional",
                    diag,
                    ["branch", "trade", "log"],
                    ref,
                )
                score(
                    rows,
                    d,
                    {k: plan[k] for k in ("all", "clear")},
                    split,
                    "board",
                    costs,
                    ["trade", "repeat", "double", "second", "path", "win"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteberylscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
