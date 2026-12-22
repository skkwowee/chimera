"""Pyromorphite. Pricing risk to the C4 carrier.
Isolation weights fallen carriers by distance to surviving Ts at
fixed poses. This cannot establish whether C4 actually drops.
"""

import numpy as np
import pandas as pd
from adamitenet16 import RAYS, align
from pyromorphitebomb16 import inventory
from pyromorphiteprice16 import (
    CODE,
    FILE,
    REF,
    SETS,
    conditions,
    development,
    distributions,
    estimate,
    forms,
    g,
    law,
    load,
    m,
    masks,
    price,
    read,
    roster,
    targets,
)


def carrier_loss(z, w):
    c4, _ = inventory(z, w)
    with np.load(RAYS) as f:
        x = f["pose"][align(f, z), :5, :3]
    i = np.arange(len(x))
    holder = c4.argmax(1)
    v = c4.any(1)
    distance = np.linalg.norm(x - x[i, holder, None], axis=2)
    near = np.exp(-distance / 500) * z["live"][:, :5]
    near[i, holder] = 0
    fallen = SETS[:, holder].T * v[:, None]
    cover = np.zeros_like(fallen, dtype="f")
    for j in range(5):
        np.maximum(cover, (1 - SETS[:, j]) * near[:, j, None], out=cover)

    def side(q):
        return np.stack([q, np.zeros_like(q)], 1)

    return side(fallen), side(fallen * (1 - cover))


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]]
    best, total = carrier_loss(z, w)
    idx = targets(z)[-1].reshape(-1, 2, 5) @ CODE
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    with np.load(REF) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            mass = law(f[split + "_none"], z)
            ref = estimate(z, cv, x, b - a)
            pred = dict(base=(ref[:, j - i + 5] * mass).sum(1))
            prob = distributions(bank[split], z["live"])
            for name, q, center in (
                ("carrier", [best], False),
                ("alone", [total], False),
                ("raw", [best, total], False),
            ):
                actual, possible = conditions(z, idx, prob, q, center)
                out = price(z, cv, x, b - a, actual, possible, mass)
                pred[name] = out["named"]
                if name in ("alone", "raw"):
                    for k in ("flat", "wrong"):
                        pred[name + k] = out[k]
            loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
            for scope, ix in masks(z, w, us, them).items():
                for v, u in [("base", k) for k in ("carrier", "alone", "raw")] + [
                    (k + s, k) for k in ("alone", "raw") for s in ("flat", "wrong")
                ]:
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, v + "_vs_" + u, ["win"], loss[v][ix], loss[u][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "pyromorphiterecover.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
