"""Cerussite. Which potential gun fights are reachable?

Keep Lazulite Gate's one-second quiet clock and 50 ordered kill pairs.
Compare directed nav distances with straight distance at three prefix
times, retaining the observer's projected rays. Distinguish the cost
of route separation, observed closure, direction of extrapolation,
and facing or moving toward a nearby waypoint. Wrong transfers the
path block to a different living opponent when possible. Reverse
changes the extrapolations only. Primary strict first quiet retained
pair Brier for road vs air. Development only.
"""

import numpy as np
from cerussitebank16 import FILE
from gapfresh16 import rotate
from lazulitegate16 import OUT, Gate, decode, inputs, objective, run, target, torch
from petalitenet16 import tensor

MAIN = ("road", "air", "park", "wrong")
TEST = ("reverse", "unsigned", "heading", "empty", "still", "silent", "rotate", "inactive", "veil", "direct", "alone")


def path(s, k):
    return OUT / f"cerussitenet-{s}-{k}-local.npz"


def cache(z, b):
    if "nav" not in z:
        with np.load(FILE) as f:
            np.testing.assert_array_equal(f["u"], b["u"])
            z["nav"] = {k: f[k].astype("f") for k in ("road", "direct", "cues", "ok")}
    return z["nav"]


def features(z, b, k):
    nav = cache(z, b)
    x = nav["direct"] if k == "air" else nav["road"]
    speed = (x[:, 0] - x[:, 2]) * 2
    fast = (x[:, 1] - x[:, 2]) * 4
    pace = (0.65 * speed + 0.35 * fast).clip(-400, 400)
    if k == "park":
        pace = pace * 0
    if k == "unsigned":
        pace = abs(pace)
    if k == "reverse":
        pace = -pace
    dist = x[:, 2]
    now = np.exp(-dist / 700)
    soon = np.exp(-(dist - pace).clip(0) / 700)
    later = np.exp(-(dist - 2.5 * pace).clip(0) / 700)
    slot = np.arange(10)
    i = slot[:, None]
    j = (i < 5) * 5 + np.arange(5)
    same = (i >= 5) * 5 + np.arange(5)
    live = b["live"]
    ally = (i != same) & live[:, same]
    team = (now[:, i, same] * ally).max(2)
    shared = later[:, same[:, None, :], j[:, :, None]]
    shared = (shared * ally[:, :, None, :] * now[:, i, same][:, :, None, :]).max(3)
    rel = np.stack(
        [now, now**2, dist.clip(max=3500) / 1500, dist < 500, dist < 1000, soon, later, soon - now, later - soon], -1
    )
    geo = nav["cues"] if k == "heading" else nav["cues"] * 0
    info = np.concatenate([rel, rel.swapaxes(1, 2), geo, geo.swapaxes(1, 2)], -1)[:, i, j]
    support = np.stack(np.broadcast_arrays(team[:, :, None], team[:, j], shared), -1)
    info = np.concatenate([info, support], -1)
    if k == "wrong":
        other = rotate(live)[:, j] % 5
        info = np.take_along_axis(info, other[..., None], 2)
    if k == "empty":
        info = info * 0
    return info.reshape(len(x), 2, 5, 5, -1).astype("f")


def design(z, b, k):
    x, e = inputs(z, b, k)
    info = tensor(features(z, b, k)) * e[..., -1:]
    return x, torch.cat([e[..., :-1], info, e[..., -1:]], -1)


def output(b, s, k, q):
    assert q[..., :7].sum(1).max() <= 1.00001
    assert not (q[..., :7] * ~b["possible"][..., None]).any()
    np.savez(path(s, k), u=b["u"], pred=np.rint(q[b["possible"]] * 65535).astype("u2"))


if __name__ == "__main__":
    run(Gate, target, objective, decode, MAIN, TEST, design, output, short=True)
