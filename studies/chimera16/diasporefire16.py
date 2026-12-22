"""Diaspore. Can a recent sequence of shots identify the next gun kill?

Use only previous 1.5 s of demo events. Count discharges by each
player and hits in each direction, including recent damage received
from a particular opponent. Compare fixed-width null, moving the
history among friendly slots, delaying the window and omitting shots
or damage. Primary strict first-pair score vs blank. Development only.
"""

import numpy as np
from cassiteritenet16 import design as prior
from gapfresh16 import rotate
from lazulitegate16 import OUT, Gate, decode, objective, run, target, torch
from petalitenet16 import tensor

MAIN = ("events", "blank")
TEST = ("swap", "lag", "dry", "gun", "still", "veil", "silent", "direct")


def path(s, k):
    return OUT / f"diasporefire-{s}-{k}-local.npz"


def history(z, b, lag):
    key = f"prefix_{lag}"
    if key not in z:
        with np.load(OUT / "popfire-local.npz") as f:
            r, t, s, v, gun, kind, hp = f["events"].astype("i8").T
        u = b["u"]
        tick = z["tick"][u].astype("i8") - lag
        clock = z["r"][u].astype("i8")
        slot = np.arange(10)
        shots = (kind == 2) & (gun == 1) & (s >= 0)
        damage = (kind == 0) & (hp > 0) & (s >= 0) & (v >= 0) & (gun == 1) & (s // 5 != v // 5)

        def recent(src, ids, use, m):
            at = np.sort((m * r[use] + src[use]) * 10**7 + t[use])
            end = (m * clock[:, None] + ids) * 10**7 + tick[:, None]
            right = at.searchsorted(end, side="right")
            age = end - np.r_[-(10**16), at][right]
            counts = [right - at.searchsorted(end - h, side="right") for h in (8, 32, 96)]
            return np.stack(
                [age <= 4, age <= 12, age <= 32, age <= 96, *[c.clip(0, 6) / 6 for c in counts]], -1
            ).astype("f")

        i = slot[:, None]
        j = (i < 5) * 5 + np.arange(5)
        fired = recent(s, slot, shots, 10)
        hurt = recent(v, slot, damage, 10)
        hit = recent(10 * s + v, (10 * i + j).ravel(), damage, 100).reshape(len(u), 10, 5, -1)
        z[key] = (fired, hurt, hit)
    return z[key]


def design(z, b, k):
    x, e = prior(z, b, k if k in ("still", "veil", "silent") else "line")
    gun, hurt, hit = history(z, b, 32 if k == "lag" else 0)
    if k in ("dry", "blank"):
        gun = gun * 0
    if k in ("gun", "blank"):
        hurt, hit = hurt * 0, hit * 0
    if k == "swap":
        who = rotate(b["live"])
        row = np.arange(len(x))[:, None]
        gun, hurt, hit = gun[row, who], hurt[row, who], hit[row, who]
    h = hit.reshape(len(x), 2, 5, 5, -1)
    me = np.concatenate([gun, hurt], -1).reshape(len(x), 2, 5, -1)
    other = np.broadcast_to(me[:, ::-1, None], (*h.shape[:-1], me.shape[-1]))
    info = np.concatenate([h, h[:, ::-1].swapaxes(2, 3), other], -1)
    live = b["live"].reshape(len(x), 2, 5, 1)
    return torch.cat([x, tensor(me * live)], -1), torch.cat([e[..., :-1], tensor(info) * e[..., -1:], e[..., -1:]], -1)


def output(b, s, k, q):
    assert q[..., :7].sum(1).max() <= 1.00001
    assert not (q[..., :7] * ~b["possible"][..., None]).any()
    np.savez_compressed(path(s, k), u=b["u"], pred=np.rint(q[b["possible"]] * 65535).astype("u2"))


if __name__ == "__main__":
    run(Gate, target, objective, decode, MAIN, TEST, design, output, short=True)
