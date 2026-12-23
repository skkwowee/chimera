"""Estimate the specific teammate's chance of a return conditional on a
candidate kill. All within-second gun kills enter training. Predictions
for held pairs use no realized kill, timing, or subsequent pose."""

import numpy as np
from crocoiteeuclaseduelnet16 import FILE as NET
from crocoiteeuclaseduelnet16 import (
    OUT,
    RAYS,
    ROOT,
    WALL,
    development,
    events,
    fit,
    g,
    rotate,
    sample,
    torch,
)
from crocoiteeuclaseduelrisk16 import FILE as RISK

FILE = ROOT / "crocoiteeuclaseduelthird-local.npz"
NAMES = ["return", "two", "hit", "early", "within", "sees", "fires"]


def build(z):
    with np.load(NET) as f, np.load(RISK) as b, np.load(RAYS) as a, np.load(WALL) as w:
        s, q, j = f["s"], f["q"], f["j"]
        chosen = np.unique(np.concatenate([b[name + "_index"] for name in ("strict", "teams", "maps")]))
        prior = f["y"]
        union = np.union1d(chosen, np.flatnonzero(prior[:, 7:9].any(1)))
        pair = np.repeat(union, 2)
        side = np.tile([0, 1], len(union))
        k = f["t"][pair]
        src = np.where(side == 0, f["u"][pair], f["v"][pair])
        dst = np.where(side == 0, f["v"][pair], f["u"][pair])
        x = a["now"]
        line = w["line"][:, :4]
        angle = w["angle"][:, :4]
    alive = x[:, :, 5] > 0
    seen = line & (angle <= 45) & (x[:, None, :, 14, None] <= 0)
    valid = alive[k] & (np.arange(10) // 5 == dst[:, None] // 5) & (np.arange(10) != dst[:, None])
    row, ally = np.where(valid)
    r = z["r"][s[q]]
    clock = z["t"][s[q]] + 32 * (1 + j)
    with np.load(OUT / "popfire-local.npz") as f:
        rnd, t, u, v, gun, kind, hp = f["events"].T
    legal = (gun == 1) & (u >= 0) & (v >= 0) & (u // 5 != v // 5)

    def lookup(mask, h, left, right, delay=0):
        ix = mask & legal
        keys = np.sort((rnd[ix].astype(np.int64) * 100 + u[ix] * 10 + v[ix]) * 10**7 + t[ix])
        ref = (r[h].astype(np.int64) * 100 + left * 10 + right) * 10**7 + clock[h]
        return np.r_[keys, 10**18][np.searchsorted(keys, ref + delay, "right")] - ref

    kill = lookup(kind == 1, k, src, dst)
    train = kill <= 64
    np.testing.assert_array_equal(train, prior[pair, 7 + side])
    h = k[row]
    a = src[row]
    b = dst[row]
    lag = kill[row].clip(max=64)
    ret = lookup(kind == 1, h, ally, a, lag)
    hit = lookup((kind == 1) | ((kind == 0) & (hp > 0)), h, ally, a, lag)
    clock10 = (r[:, None].astype(np.int64) * 100 + np.arange(10)) * 10**7 + clock[:, None]
    count = events(z)
    cues = np.stack([count(name, -32, 0, clock10) > 0 for name in ("shot", "step", "take")], axis=2)
    # Apply future events only to conditional labels.
    from crocoitephenakiteroll16 import RAY

    with np.load(RAY) as f:
        pre = f["seen"][q[h], 4 * j[h] + (lag - 1) // 8, ally, a]
    fires = count("shot", lag - 1, lag + 32, clock10[h, ally]) > 0
    labels = np.c_[ret <= 64, ret <= lag + 128, hit <= lag + 128, ret <= lag + 32, hit <= 64, pre, fires].astype("f")
    answers = np.bincount(row, weights=labels[:, 0], minlength=len(k))
    np.testing.assert_array_equal(answers[train], prior[pair, 13 + side][train])
    perm = rotate(alive)

    def make(mode):
        player = perm[h, ally] if mode == "wrong" else ally
        cols = []
        for who in (a, b, player):
            pose = x[h, who]
            cols.extend([pose[:, 5], pose[:, 7], pose[:, 8].clip(0, 30), pose[:, 9], pose[:, 14] > 0])
            cols.extend((cues[h, who] * (mode != "mute")).T)
        for left, right in ((player, b), (player, a), (a, b)):
            gap = np.linalg.norm(x[h, left, :3] - x[h, right, :3], axis=1)
            cols.extend([np.exp(-gap / 600), gap])
        for ix in range(4):
            l = 0 if mode == "freeze" else ix
            for left, right in ((player, a), (a, player), (a, b)):
                gaze = angle[h, l, left, right]
                visible = seen[h, l, left, right]
                cols.extend([visible, line[h, l, left, right], gaze, np.exp(-gaze / 12) * visible])
        m = np.column_stack(cols).astype("f")
        if mode == "distance":
            m[:, -48:] = 0
        return m

    return dict(
        s=s, q=q, j=j, pair=pair, k=k, side=side, row=row, ally=ally, kill=kill, ret=ret, train=train, y=labels
    ), make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    row = a["row"]
    i = a["s"][a["q"][a["k"][row]]]
    xx = {k: make(k) for k in ("full", "freeze", "wrong", "mute", "distance")}
    print(len(i), a["y"][a["train"][row]].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("direct", xx["full"])]:
            y = a["y"].copy()
            if mode == "direct":
                y[:, 1:] = 0
            a[split + "_" + mode] = fit(x, y, tr[:, i] & a["train"][row], te[:, i], 1151, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
