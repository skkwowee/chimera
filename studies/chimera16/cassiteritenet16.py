"""Cassiterite. Does access to a firing angle identify a coming duel?

Each ordered shooter-victim pair gets two directions of line access.
Distinguish direct threat, exposure to an extra opponent at that
angle and another teammate's ability to reach the same target.
Use the Cerussite Gate with the same route block in all variants.
Primary strict first quiet retained pair score vs blank. Development.
"""

import numpy as np
from cassiteritebank16 import FILE
from cerussitenet16 import design as road
from gapfresh16 import rotate
from lazulitegate16 import OUT, Gate, decode, objective, run, target, torch
from petalitenet16 import tensor

MAIN = ("line", "blank", "free", "solo")
TEST = ("simple", "wrong", "risk", "cover", "fixed", "still", "silent", "rotate", "veil", "inactive", "direct", "alone")


def path(s, k):
    return OUT / f"cassiteritenet-{s}-{k}-local.npz"


def cache(z, b):
    if "angles" not in z:
        with np.load(FILE) as f:
            np.testing.assert_array_equal(f["u"], b["u"])
            a = f["active"]
            x = np.zeros((*a.shape, 12), "f")
            x[a] = f["lines"]
        i = np.arange(10)[:, None]
        j = 5 * (i < 5) + np.arange(5)
        np.testing.assert_array_equal(a[:, i, j].reshape(-1, 50), b["possible"])
        z["angles"] = x[:, i, j].reshape(-1, 2, 5, 5, 12)
    return z["angles"]


def features(z, b, k):
    x = cache(z, b)
    travel, free, here, valid, local, anywhere, face, pace, now, later, added, gap = np.moveaxis(x, -1, 0)
    dist = free if k == "free" else travel
    live = b["possible"].reshape(dist.shape)
    if k == "fixed":
        pace = pace * 0
    reach = np.exp(-dist / 300) * live
    geometry = np.stack([here, local, anywhere, reach, reach**2, dist < 125, dist < 375, dist.clip(0, 1800) / 900], -1)
    follow = np.stack([valid, face, pace, face * reach, pace * reach, gap.clip(max=2000) / 1000], -1)
    if k in ("free", "simple"):
        follow *= 0
    # Cost of reaching an angle which is also covered by a third player.
    risk = np.stack([now / 3, later / 3, added / 3, reach * (later == 0), reach * (added > 0)], -1)
    # Friendly reach excludes the shooter. At most four helpers per edge.
    safe = reach / (1 + later)
    available = reach[..., None, :, :] * (1 - np.eye(5, dtype="f")[:, :, None])
    backup = available.max(3)
    guarded = (safe[..., None, :, :] * (1 - np.eye(5, dtype="f")[:, :, None])).max(3)
    cover = np.stack([backup, available.sum(3) / 4, guarded, reach * backup, reach * guarded], -1)
    if k in ("solo", "risk", "free", "simple", "alone"):
        cover *= 0
    if k in ("solo", "cover", "free", "simple"):
        risk *= 0
    attr = np.concatenate([geometry, follow, risk, cover], -1) * live[..., None]
    info = np.concatenate([attr, attr[:, ::-1].swapaxes(2, 3)], -1)
    if k == "wrong":
        alt = rotate(b["live"]).reshape(len(x), 2, 5)[:, ::-1] % 5
        info = np.take_along_axis(info, alt[:, :, None, :, None], 3)
    if k == "blank":
        info *= 0
    return info.astype("f")


def design(z, b, k):
    x, e = road(z, b, k if k in ("still", "silent", "rotate", "inactive", "veil", "alone") else "road")
    info = tensor(features(z, b, k)) * e[..., -1:]
    return x, torch.cat([e[..., :-1], info, e[..., -1:]], -1)


def output(b, s, k, q):
    assert q[..., :7].sum(1).max() <= 1.00001
    assert not (q[..., :7] * ~b["possible"][..., None]).any()
    np.savez_compressed(path(s, k), u=b["u"], pred=np.rint(q[b["possible"]] * 65535).astype("u2"))


if __name__ == "__main__":
    run(Gate, target, objective, decode, MAIN, TEST, design, output, short=True)
