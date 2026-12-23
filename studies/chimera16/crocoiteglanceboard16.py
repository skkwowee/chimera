"""Can independent personal histories or reciprocal aim improve the
forecast after accounting for the full spectator board?"""

import numpy as np
from crocoitebearingnet16 import (
    CACHE,
    ROOT,
    degrees,
    development,
    features,
    fit,
    g,
    labels,
    matrices,
    relations,
    rotate,
    sample,
    torch,
)
from crocoiteglancehistory16 import FILE as HISTORY
from crocoitepreaimphys16 import forward

FILE = ROOT / "crocoiteglanceboard-path-local.npz"


def links(z, s):
    x = z["x"][s, 4]
    live = x[:, :, 5] > 0
    with np.load(HISTORY) as b:
        np.testing.assert_array_equal(s, b["s"])
        q, w, p, age, point = [b[k] for k in ("q", "w", "p", "own_lag", "own_loc")]
    with np.load(CACHE) as b:
        np.testing.assert_array_equal(s, b["s"])
        route = b["route"]
    theta = degrees(x)
    facing = np.exp(-theta / 15) * (x[:, :, 14, None] <= 0)
    slot = np.arange(10)
    valid = live[:, :, None] & live[:, None, :] & (slot[:, None] // 5 != slot // 5)
    near = valid * np.exp(-route / 900)
    back = facing.transpose(0, 2, 1)
    both = facing * back
    cross = (facing * near).sum(1)[:, None, :] - facing * near
    reciprocal = np.stack([near * back, near * both, near * facing * cross, near * both * cross], 3)
    recent = np.zeros_like(near)
    recent[q, w, p] = np.exp(-age / 128)
    gap = point - x[q, w, :3]
    dist = np.linalg.norm(gap, axis=1).clip(1)
    align = ((gap * forward(x[q, w, 3:5])).sum(1) / dist).clip(-1, 1)
    held = np.zeros_like(near)
    held[q, w, p] = np.exp(-np.degrees(np.arccos(align)) / 15)
    history = np.stack([recent, recent * held, recent * recent.transpose(0, 2, 1), recent * held * back], 3)

    def pool(a):
        return np.concatenate([a.sum(2), a.max(2)], 2)

    row = np.arange(len(x))[:, None]
    perm = rotate(live)

    def make(mode):
        obs = pool(history)
        if mode == "swap":
            obs = obs[row, perm]
        return np.concatenate(
            [pool(reciprocal) * (mode in ("duel", "both", "swap")), obs * (mode in ("past", "both", "swap"))], 2
        ).astype("f")

    return make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = labels(z, 256)
    s = a["s"]
    mask, aux, design = matrices(z, a)
    x = features(z, s)("full").astype("f")
    player = design("full")
    rel = relations(z, s)("full")
    link = links(z, s)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("base", "duel", "past", "both", "swap"):
            v = np.concatenate([player, rel, link(mode)], 2)
            a[split + "_" + mode] = fit(x, a, tr[:, s], te[:, s], 368, "solo", mask, v, aux)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
