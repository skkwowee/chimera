"""Ilmenite. Spectator-only ten-player histories at +16.

Retain all Garnet decision rows. Obtain potential views at -16, hit,
+8 and +16. Compute aim convergence, reciprocal views and teammate
support for each player. Include anonymous gun and step estimates.
Use every live actor's death, shot, damage, kill and trade during
the next two seconds or to earlier round end only as supervision.
This bank contains privileged replay information. No player advice.
"""

import numpy as np
import pandas as pd
from garnetsense16 import notes
from hematitebank16 import load as source
from history16 import OUT, development
from perception16 import frame
from recoverfield16 import rays
from refugegrid16 import read

BANK = OUT / "ilmenitebank-local.npz"


def load():
    z = source()
    with np.load(BANK) as f:
        for k in ("r", "tick", "v"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


def geometry(z, d, b, idx):
    n = len(idx)
    times = np.array([-16, 0, 8, 16])
    offsets = np.searchsorted(b["off"], times)
    np.testing.assert_array_equal(b["off"][offsets], times)
    x = b["x"][idx[:, None], offsets]
    raw = x.reshape(-1, 10, 15)
    clock = (z["tick"][:, None] + times - b["start"][idx, None]).ravel() / 64
    wall, smoke = rays(d.iloc[z["r"].repeat(len(times))].reset_index(drop=True), raw, clock)
    enemy = np.arange(10)[None, :] // 5 != np.arange(10)[:, None] // 5
    wall = wall & enemy
    plain = wall & frame(raw, raw[:, :, 10] > 0)[1]
    view = plain & ~smoke & (raw[:, :, 14, None] <= 0)
    origin = raw[:, :, :3].copy()
    origin[:, :, 2] += 64 - 18 * raw[:, :, 11]
    diff = origin[:, None] - origin[:, :, None]
    diff[:, :, :, 2] -= 8
    dist = np.linalg.norm(diff, axis=-1)
    yaw, pitch = np.deg2rad(raw[:, :, 3:5]).transpose(2, 0, 1)
    aim = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    ang = np.rad2deg(np.arccos(np.clip((diff * aim[:, :, None]).sum(3) / dist.clip(1), -1, 1)))
    alive = raw[:, :, 5] > 0
    mask = enemy & alive[:, :, None] & alive[:, None, :]

    def across(q):
        return q.reshape(n, len(times), 10, 10).astype("f")

    tight = across(np.exp(-ang / 6) * mask)
    near = across(np.exp(-dist / 600) * mask)
    line = across(wall)
    scope = across(plain)
    clear = across(view)

    # Iterate only over enemy slots, avoiding teammate maxima.
    def encode(a):
        v = a[:, -1]
        old = a[:, 1]
        reach = v * tight[:, -1]
        prior = old * tight[:, 1]
        mate = (reach.sum(1, keepdims=True) - reach).clip(min=0)
        return np.stack(
            [
                v,
                v * near[:, -1],
                reach,
                v * reach,
                old,
                prior,
                v * (1 - old),
                old * (1 - v),
                a[:, 0],
                a[:, 2],
                reach - prior,
                reach * old,
                mate * v,
                mate * reach,
                reach * v.transpose(0, 2, 1),
            ],
            -1,
        )

    return x, dict(
        ten_view=encode(clear),
        ten_plain=encode(scope),
        ten_wall=encode(line),
        ten_space=np.stack([tight[:, -1], near[:, -1], tight[:, 1], near[:, 1], tight[:, 0]], -1),
    )


def signals(z, raw, k):
    n = len(k)
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    cnt = hi - lo
    r = np.repeat(np.arange(n), cnt)
    sel = np.arange(len(r)) + (lo - cnt.cumsum() + cnt)[r]
    dt = raw[sel, 1] - z["tick"][r] - 16
    keep = (dt > -32) & (dt <= 128)
    r, dt = r[keep], dt[keep]
    i, j, gun, kind, amt = raw[sel[keep], 2:].T
    dead = (kind == 1) & (j >= 0)
    fire = (kind == 2) & (gun == 1) & (i >= 0)
    step = (kind == 3) & (i >= 0)
    opp = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (gun == 1)
    hit = opp & (kind == 0) & (amt > 0)
    frag = dead & opp

    def first(m, slot):
        a = np.full((n, 10), 999)
        p = m & (dt > 0)
        np.minimum.at(a, (r[p], slot[p]), dt[p])
        return a

    death = first(dead, j)
    shot = first(fire, i)
    dealt = first(hit, i)
    kill = first(frag, i)
    first_loss = first(frag, j)
    stole = first(frag & (first(frag, i)[r, j] < dt), i)
    t = np.stack(
        [
            death <= 16,
            death <= 48,
            death <= 128,
            shot <= 32,
            shot <= 128,
            dealt <= 32,
            dealt <= 128,
            kill <= 128,
            (kill <= 128) & (death > 128),
            stole <= 128,
            (stole <= 128) & (death > 128),
            first_loss <= 128,
        ],
        2,
    )
    history = np.zeros((n, 10, 6, 4), "f")
    for channel, (event, slot) in enumerate(
        [(fire, i), (step, i), (hit, i), (hit, j), (hit & (j == z["v"][r]), i), (hit & (i == k[r]), j)]
    ):
        h = event & (dt <= 0)
        np.add.at(history, (r[h], slot[h], channel, -dt[h] // 8), 1)
    return dict(ten_y=t, ten_death=death, ten_events=history)


def main():
    z = source()
    d = development()[0]
    b = read()
    idx = pd.MultiIndex.from_arrays([b["r"], b["tick"], b["j"]]).get_indexer(
        pd.MultiIndex.from_arrays([z["r"], z["tick"], z["v"]])
    )
    assert idx.min() >= 0
    k = b["i"][idx]
    x, out = geometry(z, d, b, idx)
    raw = np.load(OUT / "popfire-local.npz")["events"]
    out.update(signals(z, raw, k))
    out.update({key: z[key] for key in ("r", "tick", "v")})
    out.update(ten_sound=notes(z, b, idx, raw), ten_k=k, ten_x=x)
    u = np.arange(len(k))
    side = z["side"][:, None] * 5 + np.arange(5)
    np.testing.assert_array_equal(out["ten_sound"][u[:, None], side], z["notes"])
    np.testing.assert_array_equal(out["ten_view"][u[:, None], side, :, 0].any(2), z["screen"])
    np.testing.assert_array_equal(out["ten_death"][u[:, None], np.c_[z["v"], k]], z["deadlines"])
    live = x[:, 1, :, 5] > 0
    out["ten_live"] = live
    assert not out["ten_y"][~live].any()
    print("changed live", np.sum(live != (x[:, -1, :, 5] > 0)), out["ten_y"].sum((0, 1)), flush=True)
    np.testing.assert_array_equal(live[u[:, None], side].sum(1), z["live"].sum(1) + 1)
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(out)
            for name, a in out.items():
                np.testing.assert_array_equal(a, f[name])
    else:
        np.savez(BANK, **out)


if __name__ == "__main__":
    main()
