"""Forecast yaw changes from early opposing emission bearings. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldbroad16 import OUT, compare, core, folds, load_forecasts, panel
from worldmany16 import race
from worldrays16 import rays
from worldturngate16 import read


def signals(d, t, r, offset):
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    cue = np.zeros((len(r), 10, 2), bool)
    for h, k in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [k, k + 1])
        _, stamp, a, _, gun, kind, _ = log[lo:hi].T
        dt = stamp - t["tick"][h]
        ok = (dt > offset) & (dt <= offset + 8) & (a >= 0)
        cue[h, a[ok & (kind == 2) & (gun == 1)], 0] = True
        cue[h, a[ok & (kind == 3)], 1] = True
    with np.load(OUT / "demosound-local.npz") as f:
        avail = f["available"][r]
    return cue, avail


def wrap(a):
    return (a + 180) % 360 - 180


def main():
    d, meta, r, g, u, s, v, _, keep, *_ = panel()
    t = core()
    old = t["x"][:, -1]
    mid, end = read(d, t, 1), read(d, t, 3)
    fresh, avail = signals(d, t, r, 0)
    prior, _ = signals(d, t, r, -8)
    live = old[:, :, 5] > 0
    keep &= avail & ((mid[:, :, 5] > 0) == live).all(1) & ~mid[:, :, 13].any(1) & ~t["miss"][:, -3]
    # No future poses enter ray construction. Only the first two snapshots are used.
    line, _, _, _ = rays(d, r, t, old, mid, mid, u, s, v)
    blocked = ~line[:, :2].any(1)
    h, player = np.where(live)
    idx = np.full(live.shape, -1)
    idx[h, player] = np.arange(len(h))
    slot = idx[u, s]
    eligible = keep[h] & (end[h, player, 5] > 0)
    yaw = mid[h, player, 3]
    delta = wrap(end[h, player, 3] - yaw)
    gap = mid[u, v, :3] - mid[u, s, :3]
    dist = np.linalg.norm(gap, axis=1)
    bearing = wrap(np.rad2deg(np.arctan2(gap[:, 1], gap[:, 0])) - yaw[slot])
    proximity = np.exp(-dist / 900)

    def pool(z):
        return np.bincount(slot, z, minlength=len(h))

    def design(mask, angle):
        # Positive and negative yaw alternatives share coefficients.
        weight = mask * proximity
        side = weight * np.sin(np.deg2rad(angle))
        return np.c_[pool(weight), pool(weight * np.cos(np.deg2rad(angle))), pool(side), pool(side * blocked)]

    def cue(z):
        return np.c_[design(z[u, v, 0], bearing), design(z[u, v, 1], bearing)]

    def expand(a):
        return np.stack([a, a * np.tile([1, 1, -1, -1], a.shape[1] // 4)], axis=1).reshape(2 * len(h), -1)

    peer = rotate(live)

    def movement(k):
        ang = wrap(mid[h, k, 3] - old[h, k, 3])
        prev = wrap(old[h, k, 3] - t["x"][h, -3, k, 3])
        vel = (mid[h, k, :2] - old[h, k, :2]).clip(-64, 64)
        axis = np.deg2rad(yaw)
        lateral = (-np.sin(axis) * vel[:, 0] + np.cos(axis) * vel[:, 1]) / 32
        return np.c_[
            np.abs(ang) / 45,
            np.abs(prev) / 45,
            np.tanh(ang / 8),
            np.tanh(prev / 8),
            np.linalg.norm(vel, axis=1) / 32,
            np.abs(lateral),
            lateral,
            ang / 45,
        ]

    base = np.c_[
        np.ones(len(h)),
        mid[h, player, 5] / 100,
        (old[h, player, 5] - mid[h, player, 5]) / 100,
        mid[h, player, 14].clip(0, 1),
        fresh[h, player],
        player == t["s"][h],
    ]
    state = np.c_[
        np.repeat(base, 2, axis=0),
        expand(np.c_[design(1, bearing), design(line[:, 1], bearing), design(v == t["s"][u], bearing), cue(prior)]),
    ]
    inertia = expand(movement(player))
    fixed = np.c_[state, inertia]
    add = expand(cue(fresh))
    wrong = expand(cue(fresh[np.arange(len(r))[:, None], peer]))
    # Exclude self when pooling friendly emissions. Preserve original relative bearings.
    friendly = (old[h, :, 5] > 0) & (np.arange(10) // 5 == player[:, None] // 5) & (np.arange(10) != player[:, None])
    friendly_gap = mid[h, :, :3] - mid[h, player, None, :3]
    friendly_ang = np.deg2rad(wrap(np.rad2deg(np.arctan2(friendly_gap[:, :, 1], friendly_gap[:, :, 0])) - yaw[:, None]))
    friend_weight = np.exp(-np.linalg.norm(friendly_gap, axis=2) / 900) * friendly

    def relative(flags):
        wgt = friend_weight * flags
        return np.c_[
            wgt.sum(1),
            (wgt * np.cos(friendly_ang)).sum(1),
            (wgt * np.sin(friendly_ang)).sum(1),
            (wgt * np.sin(2 * friendly_ang)).sum(1),
        ]

    totals = np.repeat(
        np.c_[*[pool(fresh[u, v, c]) for c in range(2)], (fresh[h] * friendly[:, :, None]).sum(1)], 2, axis=0
    )
    counts = np.c_[fixed, totals]
    ally = expand(np.c_[relative(fresh[h, :, 0]), relative(fresh[h, :, 1])])
    geo = np.c_[counts, expand(np.c_[relative(1), relative(prior[h, :, 0]), relative(prior[h, :, 1])])]
    # Cycle among other live teammates only, keeping per-player totals fixed.
    alt = np.broadcast_to(np.arange(10), friendly.shape).copy()
    for shift in range(4, 0, -1):
        other = 5 * (np.arange(10) // 5) + (np.arange(10) + shift) % 5
        alt = np.where(friendly[:, other], other, alt)
    shuffled = fresh[h[:, None], alt]
    np.testing.assert_array_equal((shuffled * friendly[:, :, None]).sum(1), (fresh[h] * friendly[:, :, None]).sum(1))
    placebo = expand(np.c_[relative(shuffled[:, :, 0]), relative(shuffled[:, :, 1])])
    designs = dict(
        count=counts,
        friend=np.c_[counts, ally],
        enemy=np.c_[counts, add],
        joint=np.c_[counts, add, ally],
        geo=geo,
        actual=np.c_[geo, ally],
        placebo=np.c_[geo, placebo],
        steps=np.c_[geo, ally[:, 4:]],
        shots=np.c_[geo, ally[:, :4]],
        base=fixed,
        gun=np.c_[fixed, add[:, :4]],
        both=np.c_[fixed, add],
        wrong=np.c_[fixed, wrong],
        swap=np.c_[state, expand(movement(peer[h, player])), add],
    )
    target = np.c_[delta >= 10, delta <= -10].ravel()
    key = np.repeat(np.arange(len(h)), 2)
    scopes = {
        "all": eligible,
        "blocked": eligible & (pool(~blocked) == 0),
        "blocked_step": eligible & (pool(~blocked) == 0) & (pool(fresh[u, v, 1] & (dist < 1200)) > 0),
    }
    print("eligible,turns", eligible.sum(), (np.abs(delta[eligible]) >= 10).sum(), flush=True)
    rows = []
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, len(load_forecasts()[0]), split)
        tr, te = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(te.sum(0), use)
        assert not (tr & te).any()
        weights = eligible / np.bincount(g[h[eligible]], minlength=len(meta))[g[h]].clip(min=1)
        losses = {}
        for name, a in designs.items():
            p = np.zeros(len(key))
            select = eligible[key]
            p[select] = race(
                a[select],
                target[select],
                key[select],
                tr[:, h[eligible]] * weights[eligible],
                te.argmax(0)[h[eligible]],
            )
            err = (p - target).reshape(-1, 2)
            losses[name] = np.c_[(err**2).sum(1) + err.sum(1) ** 2, err.sum(1) ** 2, (err[:, 0] - err[:, 1]) ** 2]
        for scope, mask in scopes.items():
            compare(
                rows,
                meta,
                g[h],
                mask & use[h],
                32,
                scope,
                split,
                losses,
                [("both", k) for k in ["base", "gun", "wrong", "swap"]]
                + [("joint", "base"), ("friend", "count"), ("enemy", "count"), ("count", "base")]
                + [("actual", k) for k in ["geo", "placebo", "steps", "shots", "base"]],
                ["yaw", "any", "signed"],
            )
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldbearing16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
