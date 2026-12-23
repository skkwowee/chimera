"""Measure crossfire and teammate cover on live players.
Per rival maximize over pairs of allies, then sum rivals.
Crossfire: both allies aiming at the rival. Cover: one ally
aiming at the rival while the rival aims at the other ally.
Weight by sine of half their 3D angular separation from that rival.
Wrong rotates ally positions within living teammates before computing
the angle. Prior uses impact geometry with +32 survivors.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, groups, m, plans, price, truth
from crocoitebuynet16 import FILE, rotate
from crocoitec4focus16 import models


def angles(z, prior=False):
    live = z["live"]
    state = z["x"][:, 0 if prior else 2]
    pos = state[:, :, :3].copy()
    pos[:, :, 2] += 64 - 18 * state[:, :, 11]
    vis = z["clear"][:, 1 if prior else 2] & live[:, :, None] & live[:, None]
    aim = vis * np.exp(-z["angle"][:, 1 if prior else 2] / 17.19)
    peer = rotate(live)
    row = np.arange(len(pos))[:, None]
    sides = []
    for side in range(2):
        a = np.arange(5) + 5 * side
        b = np.arange(5) + 5 * (1 - side)
        i, j, k = np.indices((5, 5, 5)).reshape(3, -1)
        ix = i != k
        i, j, k = a[i[ix]], b[j[ix]], a[k[ix]]

        def vector(u, j=j):
            v = pos[row, u] - pos[:, j]
            return v / np.linalg.norm(v, axis=2, keepdims=True).clip(1)

        current = 0.5 * np.linalg.norm(vector(i) - vector(k), axis=2)
        wrong = 0.5 * np.linalg.norm(vector(peer[:, i]) - vector(peer[:, k]), axis=2)

        def pool(v):
            return v.reshape(len(v), 5, 5, 4).max((1, 3)).sum(1)

        pair = aim[:, i, j] * aim[:, k, j]
        cover = aim[:, j, i] * aim[:, k, j]
        raw = vis[:, i, j] & vis[:, k, j]
        sides.append(
            np.column_stack(
                [
                    pool(v)
                    for v in (
                        raw,
                        raw * current,
                        pair,
                        cover,
                        pair * current,
                        cover * current,
                        pair * wrong,
                        cover * wrong,
                    )
                ]
            )
        )
    return np.stack(sides, 2)


def main():
    d, z, bank = data(FILE)
    x = models(d, z)
    base = np.c_[x["clock"], x["both"][:, -8:]]
    v = angles(z)
    old = angles(z, True)

    def extra(a):
        return np.c_[base, a.reshape(len(v), -1)]

    designs = dict(
        base=base,
        lines=extra(v[:, :2]),
        flat=extra(v[:, 2:4]),
        cross=extra(v[:, 4]),
        cover=extra(v[:, 5]),
        aligned=extra(v[:, 4:6]),
        wrong=extra(v[:, 6:]),
        prior=extra(old[:, 4:6]),
    )
    win = d.win.to_numpy()[z["r"]].astype(float)
    _, delta, _, trade = truth(z)
    units = groups(z)
    units["potential"] = plans(z, v[:, 0].sum(1) > 0)["round"]
    units["wide"] = plans(z, v[:, 1].sum(1) > 0.5)["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = bank[split + "_combined"][:, 10:21]
        losses = {}
        for k, a in designs.items():
            cost, direct = price(a, win, delta, cv)
            prob = np.zeros(len(win))
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(a, tr)
                prob[te] = m.expit(st(a[te]) @ m.logistic(train, trade[tr], penalty=120))
            losses[k] = np.c_[((cost * p).sum(1) - win) ** 2, (direct - win) ** 2, (prob - trade) ** 2]
        for scope, (r, reduce) in units.items():
            err = {k: reduce(vv) for k, vv in losses.items()}
            for k, vv in err.items():
                if k != "aligned":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "aim",
                        split,
                        scope,
                        k + "_vs_aligned",
                        ["win", "direct", "trade"],
                        vv,
                        err["aligned"],
                    )
            if scope in ("round", "wide"):
                print(split, scope, len(r), {k: a.mean(0).round(6).tolist() for k, a in err.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteechocross.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
