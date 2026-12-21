"""Cutoff-only predictors for the fate of each possible first-hit pair.

State uses the two sides' current numbers and health. Pair uses range,
aim, activity and movement. Loadout keeps the correct pair and compares
their equipment to a cyclic living teammate's. Support tests whether
another ready teammate has a line to that same rival. To control for
general availability, rotate only the opposing target of the supporter.
All indicators describe spectator geometry or observed demo events.
"""

import numpy as np
import pandas as pd
from commitwave16 import data
from firstrike16 import I, J
from history16 import OUT, development


def read():
    with np.load(OUT / "coststate-local.npz") as f:
        return dict(f)


def main():
    d, h, _, _ = development()
    g, _ = data()
    with np.load(OUT / "edgeboard-local.npz") as f:
        r = f["r"]
        v = f["valid"]
        x = f["state"]
        cue = f["cue"]
        line = f["side"]
        moving = f["forward"]
    np.testing.assert_array_equal(r, g["r"])
    n = len(r)
    ix = np.arange(n)[:, None]
    live = g["live"]
    peer = g["peer"]
    np.testing.assert_array_equal(v, live[:, I] & live[:, J])
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1]
    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    item = hand[:, :, 0]
    usable = (item >= 4) & (hand[:, :, 1] > 0) & (hand[:, :, 2] == 0)
    count = live.reshape(n, 2, 5).sum(2)

    def field(values):
        return (values * live).reshape(n, 2, 5).sum(2)

    def stack(*cols):
        z = np.stack(np.broadcast_arrays(*cols), axis=2).astype("f")
        assert np.isfinite(z).all()
        return z * v[:, :, None]

    size = field(g["health"])
    cost = field(g["gear"])
    active = field(usable)
    i, j = I // 5, J // 5
    base = stack(
        i,
        count[:, i],
        count[:, j],
        size[:, i],
        size[:, j],
        cost[:, i],
        cost[:, j],
        active[:, i],
        active[:, j],
        g["clock"][:, None] / 100,
    )
    close = stack(
        x[:, :, 0],
        x[:, :, 1],
        x[:, :, 2],
        x[:, :, 3],
        x[:, :, 9],
        x[:, :, 10],
        x[:, :, 22],
        x[:, :, 23],
        x[:, :, 24],
        x[:, :, 25],
        moving[:, :, 0],
        line[:, :, 0],
        line[:, :, 1],
        cue[:, :, 0],
        cue[:, :, 1],
        cue[:, :, 6],
        cue[:, :, 7],
        cue[:, :, 8],
        cue[:, :, 9],
    )

    def weapons(k):
        return [
            g["health"][ix, k],
            g["gear"][ix, k],
            h[r[:, None], -1, k, 6] / 100,
            usable[ix, k],
            item[ix, k] == 4,
            np.minimum(hand[ix, k, 1].clip(0), 30) / 30,
            hand[ix, k, 2] == 1,
            inv[ix, k, 6] > 0,
            inv[ix, k, 7:10].any(2),
            g["carrier"][ix, k],
        ]

    gear = stack(*weapons(I), *weapons(J))
    other = stack(*weapons(peer[:, I]), *weapons(peer[:, J]))
    old = h[r, -1]
    loc = old[:, :, :3]
    dist = np.linalg.norm(loc[:, :, None] - loc[:, None], axis=3)
    helper = I[:, None] // 5 * 5 + (I[:, None] + np.arange(1, 5)) % 5
    rr = ix[:, :, None]
    proximity = np.exp(-dist[rr, I[None, :, None], helper] / 650) * live[rr, helper]
    ready = usable[rr, helper]
    reverse = 5 * J + I % 5
    assert np.array_equal(I[reverse], J) and np.array_equal(J[reverse], I)

    def dual(*cols):
        return stack(*cols, *[c[:, reverse] for c in cols])

    allies = dual(proximity.max(2), (proximity * ready).max(2), (proximity * ready).sum(2))

    def watch(target):
        link = 5 * helper + target[..., None] % 5
        loc = x[rr, link, 0]
        facing = x[rr, link, 2]
        aim = x[rr, link, 16] * facing
        projected = np.maximum(line[rr, link, 0], moving[rr, link, 0])
        sight = x[rr, link, 9]
        return dual(
            loc.max(2),
            (loc * aim).max(2),
            (sight * aim).max(2),
            (projected * aim).max(2),
            (proximity * aim).max(2),
            sight.max(2),
        )

    support = watch(J)
    wrong = watch(peer[:, J])
    q = dict(base=base, pair=close, gear=gear, peer=other, allies=allies, support=support, wrong=wrong)
    np.savez(OUT / "coststate-local.npz", r=r, valid=v, **q)
    rows = []
    for name, z in q.items():
        for side in (0, 1):
            sel = v & (i == side)
            rows.append(
                dict(
                    side=["T", "CT"][side],
                    model=name,
                    features=z.shape[2],
                    links=sel.sum(),
                    nonzero=np.any(z[sel] != 0, axis=1).sum(),
                    mean_abs=np.abs(z[sel]).astype(float).mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "coststate.csv", index=False)


if __name__ == "__main__":
    main()
