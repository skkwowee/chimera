"""Cutoff-only site features and loss of pressure per hypothetical casualty set.

Order sites by the current C4 and attacker formation. Model the route of
a current carrier separately from estimated pickup travel. Produce killed
player indicators solely by enumerating sets. The wrong control reassigns
the deaths within each living side while preserving team losses.
"""

import numpy as np
import pandas as pd
from breachgrid16 import MASK, grid
from commitjoint16 import data
from history16 import OUT
from scipy.special import expit


def fields():
    with np.load(OUT / "breachfield-local.npz") as f:
        return dict(f)


def build(g, t):
    r = g["r"]
    n = len(r)
    live = g["live"]
    peer = g["peer"]
    c = g["carrier"]
    i = np.arange(n)
    order = np.c_[t["site"], 1 - t["site"]]
    with np.load(OUT / "leanclock-local.npz") as f:
        np.testing.assert_array_equal(np.flatnonzero(f["pre"]), r)
        known = f["known"][r]
        travel = f["travel"][r][i[:, None], order]
        left = f["left"][r]
        wait = f["tight"][r]
        race = f["race"][r]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1].astype(bool)
    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    gun = (hand[..., 0] >= 4) & (hand[..., 1] > 0) & (hand[..., 2] == 0) & live
    dist = g["route"]
    near = np.exp(-dist / 850) * live[:, None]
    step = g["step"][:, :, -1]
    prior = g["step"][:, :, 0]
    size = live.reshape(n, 2, 5).sum(2)
    ready = (g["health"] + g["gear"] + gun) / 3
    cap = ready * live

    def team(x):
        return x.reshape(n, 2, 5).sum(2)

    def flatten(x):
        return x.reshape(n, 2, 2, 5)

    def totals(x):
        return flatten(x).sum(3).reshape(n, 4)

    def top(x):
        return flatten(x).max(3).reshape(n, 4)

    def held(x):
        return (c[:, None] * x).sum(2)

    reach = expit((600 - travel) / 140) * known[:, None]
    sec = g["clock"] / 100
    state = np.c_[
        sec,
        sec**3,
        np.exp(-left / 20),
        size,
        team(cap),
        team(g["health"] * live),
        c.any(1),
        known,
        (zone & c).any(1),
        race,
        wait,
        travel.clip(0, 4000) / 1500 * known[:, None],
        reach,
        np.exp(-travel / 600) * known[:, None],
        g["confidence"],
    ]
    close = expit((np.where(np.arange(10) < 5, 600, 900)[None, None, :] - dist) / 135) * live[:, None]
    push = totals(near)
    route = np.c_[
        top(near),
        push,
        totals(near * cap[:, None]),
        top(close),
        totals(close),
        held(near),
        held(close),
        push[:, ::2] * push[:, 1::2],
        push[:, 1::2] * reach,
        held(near) * push[:, 1::2],
    ]
    move = g["align"][:, :, :, 3]
    velocity = np.c_[
        held(step),
        held(prior),
        held(move),
        held(step * near),
        totals(step * near),
        totals(move * near),
        top(step * near),
        top(move * near),
        totals(step * live[:, None]),
        team(g["stride"][:, -1] * live),
    ]

    def look(k):
        face = g["align"][:, :, :, k]
        return np.c_[held(face), held(face * near), totals(face * near), top(face * near), totals(face * step * near)]

    def rays(key):
        with np.load(OUT / "breachlane-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            q = f[key]
        danger = 0.4 * q[..., 4] + 0.6 * q[..., 6]
        opening = q[..., 10]
        spare = q[..., 8]
        return np.c_[
            held(danger),
            held(opening),
            held(spare),
            totals(danger * near),
            top(danger * near),
            totals(opening * near),
            top(opening * near),
            totals(spare * near),
            top(opening),
        ]

    features = dict(
        state=state,
        route=route,
        velocity=velocity,
        face=look(0),
        old=look(2),
        peer=look(1),
        lane=rays("x"),
        wrong=rays("wrong"),
        back=rays("back"),
    )

    def change(ids):
        # Sum casualty contributions over the 56 possible masks in one product.
        take = np.arange(n)[:, None]

        def loss(x):
            return (x[take, ids] * live) @ MASK.T

        out = []
        for side in (0, 1):
            owner = live & (np.arange(10) // 5 == side)
            gone = loss(owner)
            out.extend([gone, 2 * ((size[:, side, None] - gone) == 0), loss(cap * owner)])
        count = np.stack(out, axis=2)
        out = [3 * loss(c)]
        for j in range(2):
            for side in (0, 1):
                owner = live & (np.arange(10) // 5 == side)
                p = near[:, j] * owner
                tight = close[:, j] * owner
                gone = loss(tight)
                exposed = gone * (1 - (tight.sum(1)[:, None] - gone).clip(0, 1))
                out.extend([loss(p), gone, loss(p * step[:, j]), exposed, exposed * reach[:, j, None]])
        return count.astype("f"), np.stack(out, axis=2).astype("f")

    count, names = change(np.broadcast_to(np.arange(10), live.shape))
    alt, other = change(peer)
    np.testing.assert_array_equal(count[:, :, [0, 1, 3, 4]], alt[:, :, [0, 1, 3, 4]])
    features.update(count=count, names=names, swapped=other)
    return features


def main():
    g, t = data()
    inp = grid()
    np.testing.assert_array_equal(g["r"], inp["r"])
    rows = []
    x = build(g, t)
    for k, v in x.items():
        assert np.isfinite(v).all(), k
        if v.ndim == 3:
            assert not v[:, 0].any()
        rows.append(
            dict(
                feature=k,
                width=v.shape[-1],
                scenarios=v.shape[1] if v.ndim == 3 else 1,
                minimum=v.min(),
                maximum=v.max(),
            )
        )
    np.savez(OUT / "breachfield-local.npz", r=g["r"], **x)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "breachfield.csv", index=False)
    print(df.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
