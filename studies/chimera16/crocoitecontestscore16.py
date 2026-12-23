"""Ordered paths, held-series scoring and first chronological replay calls.
Distinguish an opposing casualty from a return kill on the exact killer."""

import numpy as np
import pandas as pd
from crocoitecontestjoint16 import FILE as JOINT
from crocoitecontestjoint16 import margin, score, units
from crocoitecontestpath16 import FILE, OUT, development, g, sample


def read():
    with np.load(FILE) as f:
        return {k: f[k] for k in f.files}


def cells(path):
    return np.c_[path[:, :3], path[:, 3:8].sum(1)]


def group(x):
    return np.c_[x[:, 0, 0], x[:, 1:, 0].sum(1), x[:, 0, 1:].sum(1), x[:, 1:, 1:].sum((1, 2))]


def first(a, z, p, cut, mask):
    s = a["s"]
    t = z["t"][s] + a["h"]
    r = z["r"][s]
    j = np.flatnonzero((p >= cut) & mask)
    order = j[np.lexsort((s[j], -p[j], t[j], r[j]))]
    return order[np.unique(r[order], return_index=True)[1]]


def main():
    z = sample()
    d = development()[0]
    a = read()
    s, h, u, i, path, who, initial, reply = [a[k] for k in ("s", "h", "u", "i", "path", "who", "first", "reply")]
    rr = z["r"][s]
    ids, rid = np.unique(rr, return_inverse=True)
    poses = z["x"][s, np.searchsorted(z["off"], h)]
    intact = (poses[:, :, 5] > 0).all(1)
    masks = dict(all=h >= 0, onset=h == 0, late=h == 32, intact=intact)
    plan = units(dict(r=ids), rid, masks)
    y = np.eye(8)[path]
    outcome = np.eye(4)[a["cell"]]
    truth = np.eye(11)[a["margin"]]
    traded = (path == 4) | (path == 6)
    rows = []
    with np.load(JOINT) as f:
        np.testing.assert_array_equal(a["margin"], 5 + f["actual"][:, 1] - f["actual"][:, 0])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {k.removeprefix(split + "_"): v.astype(float) for k, v in a.items() if k.startswith(split + "_")}
            direct = bank.pop("direct")
            probs = {k: cells(p) for k, p in bank.items()}
            probs.update(direct=direct, head=bank["full"][:, 8:12])
            probs.update({k: group(f[split + "_" + k]) for k in ("coupled", "side", "raw")})
            probs["mean"] = (probs["full"] + probs["coupled"]) / 2

            def loss(p):
                np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-5)
                return np.c_[
                    ((p - outcome) ** 2).sum(1), (p[:, 3] - outcome[:, 3]) ** 2, (p[:, 0] - outcome[:, 0]) ** 2
                ]

            score(
                rows, d, plan, split, "cells", {k: loss(p) for k, p in probs.items()}, ["joint", "both", "none"], "full"
            )
            ml = {k: p[:, 12:23] for k, p in bank.items()}
            ml.update({k: margin(f[split + "_" + k]) for k in ("coupled", "side", "raw")})
            ml["mean"] = (ml["coupled"] + ml["full"]) / 2
            score(
                rows,
                d,
                plan,
                split,
                "margin",
                {k: np.c_[((p - truth) ** 2).sum(1), ((p - truth).cumsum(1) ** 2).sum(1)] for k, p in ml.items()},
                ["margin", "rank"],
                "full",
            )
            seq = {}
            for name, p in bank.items():
                trade = p[:, 4] + p[:, 6]
                seq[name] = np.c_[
                    ((p[:, :8] - y) ** 2).sum(1),
                    (trade - traded) ** 2,
                    ((p[:, 23:] - np.eye(4)[a["timing"]]) ** 2).sum(1),
                ]
                if name not in ("full", "duel", "mute"):
                    continue
                for kind, prob, valid in (("trade", trade, traded), ("both", probs[name][:, 3], a["cell"] == 3)):
                    for cut in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
                        pick = first(a, z, prob, cut, h >= 0)
                        if not len(pick):
                            continue
                        hit = pick[valid[pick]]
                        paid = pick[traded[pick]]
                        rows.append(
                            dict(
                                panel="alert",
                                scope=kind,
                                split=split,
                                design=name,
                                cut=cut,
                                n=len(pick),
                                possible=len(ids),
                                forecast=prob[pick].mean(),
                                hits=len(hit),
                                trades=len(paid),
                                lead=np.median(initial[hit]) if len(hit) else np.nan,
                                reply=np.median(reply[paid]) if len(paid) else np.nan,
                                long=(initial[hit] >= 16).sum(),
                                both=(a["cell"][pick] == 3).sum(),
                                none=(initial[pick] == 999).sum(),
                            )
                        )
                        if split == "strict" and name == "full" and kind == "trade" and cut == 0.2:
                            for choices in (
                                hit[initial[hit] >= 16],
                                pick[(a["cell"][pick] == 3) & ~traded[pick]],
                                pick[initial[pick] == 999],
                            ):
                                for b in choices[:2]:
                                    print(
                                        d.iloc[rr[b]][["demo", "round"]].tolist(),
                                        z["t"][s[b]] + h[b],
                                        i[b],
                                        u[b],
                                        prob[b],
                                        path[b],
                                        initial[b],
                                        who[b],
                                        a["killer"][b],
                                        reply[b],
                                        a["back"][b],
                                        a["tie"][b],
                                    )
            score(rows, d, plan, split, "sequence", seq, ["path", "trade", "time"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitecontestscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
