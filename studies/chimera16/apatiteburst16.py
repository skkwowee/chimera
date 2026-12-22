"""Apatite. Does shot timing explain which opposing pair converts?

Personal firing intervals, bursts, steps and gun HP through the read,
plus damage history of the specific pairing. Compare with older times,
wrong live teammate, pair reversal and removing history. Ammo, recent
yaw adjustment and deceleration are measured separately. The base
retains projected rays and current health, readiness and pulse bits.
Primary 51-way first gun kill vs blank history. Development only.
"""

import numpy as np
from apatitenet16 import OUT, Net, decode, inputs, objective, rotate, run, target, tensor, torch

MAIN = ("burst", "zero", "wrong")
TEST = ("old", "reverse", "quiet", "nohp", "load", "fixed", "still", "direct", "nopair")


def path(s, k):
    return OUT / f"apatiteburst-{s}-{k}-local.npz"


def summary(z, b, lag):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, s, v, gun, kind, hp = f["events"].astype("i8").T
    u = b["u"]
    n = len(u)
    slot = np.arange(10)
    tick = z["tick"][u, None] - lag
    root = z["r"][u, None].astype("i8")
    damage = (gun == 1) & (kind == 0) & (hp > 0) & (s >= 0) & (v >= 0) & (s // 5 != v // 5)

    def event(person, mask, roster=slot, base=10):
        seq = np.sort((r[mask] * base + person[mask]) * 10**7 + t[mask])
        clock = (root * base + roster) * 10**7 + tick
        last = np.searchsorted(seq, clock + 1)
        dt = clock - np.r_[-(10**16), seq][last]
        count = last[..., None] - np.searchsorted(seq, clock[..., None] - np.array([6, 15, 63, 255]))
        return np.concatenate([np.log1p(count), np.exp(-dt[..., None] / np.array([6, 48]))], -1)

    fire = event(s, (s >= 0) & (kind == 2) & (gun == 1))
    foot = event(s, (s >= 0) & (kind == 3))
    done = event(s, damage)
    taken = event(v, damage)
    pair = event(s * 5 + v % 5, damage, np.arange(50), 50).reshape(n, 2, 5, 5, -1)
    return (
        np.concatenate([fire, foot], 2),
        np.concatenate([done, taken], 2),
        np.concatenate([pair, pair[:, ::-1].swapaxes(2, 3)], -1),
    )


def design(z, b, k):
    if "burst" not in z:
        z["burst"] = [summary(z, b, a) for a in (0, 64)]
    fire, hp, pair = z["burst"][int(k == "old")]
    x, e = inputs(z, b, k)
    n = len(x)
    row = np.arange(n)[:, None]
    slot = z["order"][b["u"]]
    a, c, d = [z["pos"][b["u"], t][row, slot] for t in range(3)]

    def speed(v, w):
        return np.linalg.norm(v[..., :2] - w[..., :2], axis=-1) / 64

    v = speed(d, c)
    w = speed(c, a)
    ammo = d[..., 8]
    gear = np.stack(
        [
            ammo.clip(0, 35) / 35,
            (ammo <= 4) & (ammo > 0),
            ammo <= 0,
            ammo > c[..., 8],
            (c[..., 8] - ammo).clip(0, 5),
            c[..., 9],
            c[..., 14] > 0,
        ],
        -1,
    )
    motion = np.stack(
        [
            v - w,
            w,
            v < 0.23,
            (v < 0.23) & (w > 0.35),
            np.cos(np.deg2rad(d[..., 3] - a[..., 3])),
            (a[..., 5] - d[..., 5]) / 100,
        ],
        -1,
    )
    if k in ("quiet", "load"):
        fire = fire * 0
    if k in ("nohp", "load"):
        hp = hp * 0
    if k in ("nohp", "load", "nopair"):
        pair = pair * 0
    if k == "reverse":
        pair = pair[:, ::-1].swapaxes(2, 3)
    if k == "fixed":
        motion = motion * 0
    if k == "wrong":
        peer = rotate(b["live"])
        fire = fire[row, peer]
        hp = hp[row, peer]
        pair = np.take_along_axis(pair, (peer % 5).reshape(n, 2, 5, 1, 1), 2)
    nodes = np.concatenate([fire, hp, gear, motion], 2) * b["live"][..., None]
    if k == "zero":
        nodes = nodes * 0
        pair = pair * 0
    h = tensor(nodes.reshape(n, 2, 5, -1).astype("f"))
    info = torch.cat([tensor(pair.astype("f")), h.flip(1)[:, :, None].expand(-1, -1, 5, -1, -1)], -1)
    return torch.cat([x, h], -1), torch.cat([e[..., :-1], info * e[..., -1:], e[..., -1:]], -1)


def output(b, s, k, q):
    assert not (q * ~b["possible"][..., None]).any()
    assert q.sum(1).max() <= 1.00001
    np.savez(path(s, k), u=b["u"], pred=np.rint(q[b["possible"]] * 65535).astype("u2"))


if __name__ == "__main__":
    run(Net, target, objective, decode, MAIN, TEST, design, output)
