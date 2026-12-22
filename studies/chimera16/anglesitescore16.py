"""Anglesite. Six-way actor scores and transfer to win probability.

First is earliest eligible clock in each round or phase. Equal,
distance and rotating actor probabilities keep the event rate.
Integrate into Orpiment's T win branches with fixed casualty law.
"""

import numpy as np
import pandas as pd
from anglesitebank16 import load, rotate
from anglesitefire16 import FILE as GPU
from anglesitefire16 import targets
from orpimentscore16 import CARGO, OUT, PRICE, REACH, SPLIT, assess, development, gather

FILE = OUT / "anglesitescore-review-local.npz"


def full(a):
    return np.c_[a, 1 - a.sum(1)]


def main():
    z = load()
    y = targets(z)
    frame = development()[0].iloc[z["r"]]
    rows = []
    n = len(y)
    h = z["item"][:, :5, 0]
    loose = z["release"][:, 0] > 0
    point = (z["cur"][:, :5, :3] * h[:, :, None]).sum(1) + loose[:, None] * z["release"][:, 4:]
    dist = np.linalg.norm(point[:, None] - z["cur"][:, :5, :3], axis=2)
    avail = z["live"][:, :5]
    near = avail * np.exp(-dist / 350) * np.where(h, 0.08, 1.0)
    near /= near.sum(1, keepdims=True)
    pick = np.where(h.any(1, keepdims=True), h, near)
    row = np.arange(n)[:, None]
    peer = rotate(z["live"])[:, :5]
    for s in SPLIT:
        r = gather(GPU, z, s)
        q = {k: v for k, v in r.items() if not k.endswith("_plant")}
        for j, k in enumerate(("pickup", "planter")):
            actor = {a: v[:, 5 * j : 5 * j + 5] for a, v in q.items()}
            prob = actor["joint"]
            mass = prob.sum(1, keepdims=True)
            actor.update(
                shuffle=prob[row, peer],
                equal=mass * avail / avail.sum(1, keepdims=True),
                rule=mass * (pick if j else near),
            )
            actual = y[:, 35 + 6 * j : 41 + 6 * j]
            estimates = {a: full(v) for a, v in actor.items()}
            assess(rows, z, frame, s, k, actual, estimates, ["joint"])
            for phase, m in [("held", h.any(1)), ("loose", loose)]:
                assess(
                    rows,
                    dict(r=z["r"][m]),
                    frame.iloc[m],
                    s,
                    k + "_" + phase,
                    actual[m],
                    {a: v[m] for a, v in estimates.items()},
                    ["joint"],
                )
        for k, t, block in [
            ("early", z["future"][:, 4] <= 320, 10),
            ("same", (z["future"][:, 4] <= 1280) & (z["case"] == 0) & (z["future"][:, 5] == z["future"][:, 1]), 15),
        ]:
            p = {a: v[:, block : block + 5] for a, v in q.items() if a != "direct"}
            if len(p) > 1:
                assess(
                    rows, z, frame, s, k, full(y[:, 35:40] * t[:, None]), {a: full(v) for a, v in p.items()}, ["joint"]
                )
        for k, t, b in [("drop", y[:, 47], -2), ("any_pickup", 1 - y[:, 40], 0)]:
            p = {a: v[:, b] if b else v[:, :5].sum(1) for a, v in q.items()}
            assess(rows, z, frame, s, k, t, p, ["joint"])
        old = gather(REACH, z, s)
        price = gather(PRICE, z, s)
        with np.load(CARGO) as c:
            previous = (old["full_plant"] + old["direct_plant"] + c[s]) / 3
        base = (r["joint_plant"] + r["direct_plant"]) / 2
        mix = (previous + base) / 2
        plans = {k: v[:, 5:10].sum(1) for k, v in q.items()}
        wins = {k: v[:, -1] for k, v in q.items()}
        wins["old"] = price["old"]
        for k, x in [("previous", previous), ("actor", base), ("mix", mix)]:
            plans[k] = (z[s] * x).sum(1)
            transfer = (z[s] * (x * price["yes"] + (1 - x) * price["no"])).sum(1)
            wins["stage_" + k] = transfer
            wins["blend_" + k] = (price["old"] + transfer) / 2
        assess(rows, z, frame, s, "plant", z["case"] == 0, plans, ["joint", "mix"])
        assess(rows, z, frame, s, "win", z["win"], wins, ["blend_mix", "joint"])
        if s == "strict":
            np.savez_compressed(
                FILE,
                r=z["r"],
                tick=z["tick"],
                p=q["joint"],
                direct=q["direct"],
                plant=plans["mix"],
                win=wins["blend_mix"],
            )
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "anglesitescore.csv", index=False, float_format="%.9f")
    print(a.query("split=='strict' and scope=='all' and ref=='direct' and model=='joint'").to_string(index=False))


if __name__ == "__main__":
    main()
