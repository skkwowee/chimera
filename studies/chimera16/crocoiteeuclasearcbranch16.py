"""Learn the second directed event conditional on a hypothetical first pair and time bin."""

import numpy as np
from crocoiteeuclasearcdata16 import G, V, load, prior, store
from crocoiteeuclaseopalinerace16 import order
from crocoiteeuclaseyarrownet16 import SPLITS, gpu, path, solve

# First pair on rows, conditional second pair on columns.
ALLOW = (V[:, None] != V) & (V[:, None] != G)
REPLY = G[:, None] == V
REPEAT = G[:, None] == G
SAME = V[:, None] // 5 == V // 5
ROLE = np.stack([REPLY, REPEAT, ~SAME & ~REPLY, SAME & ~REPEAT], 2)
assert (ROLE.sum(2) == 1).all()
TIME = np.array([[2, 0], [0, 0], [0, 2]], float)


def inputs(f, arc, tag):
    s = f["32_slots"]
    main = np.dstack([np.ones_like(s[:, :, :1]), s[:, :, [0, 1, 2, 3, 5, 6, 14, 15, 16, 18, 19]]])
    if tag == "roster":
        return main
    x = np.dstack([main, f["32_range"], f["32_aim"][:, :, :3], f["32_lead"][:, :, :3]])
    if tag == "duel":
        return x
    mode = "shuffle" if tag == "shuffle" else "stale" if tag == "stale" else "cue"
    x = np.dstack([x, f["32_motion"], s[:, :, [11, 12, 24, 25]], arc["32_cross"][:, :, [1, 4, 7, 10]]])
    if tag == "motion":
        return x
    return np.dstack([x, f["32_" + mode][:, :, [0, 1, 4, 5, 8, 9, 12, 13]]])


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as a:
        valid = a["32_valid"]
    with np.load(prior("data")) as f:
        f = dict(f)
    with np.load(store("data")) as a:
        arc = dict(a)
    victim, gun, t, two, tie = order(b)
    r = np.flatnonzero(valid & ~tie & (t[:, 0] <= 128))
    col = victim[r, 0] * 5 + gun[r, 0] % 5
    assert f["y"][r, col].all()
    clock = (t[r, 0] - 33) // 32
    mask = f["mask"][r] & ALLOW[col]
    y = (victim[r, 1, None] == V) & (gun[r, 1, None] == G) & two[r, None]
    assert not y[~mask].any() and np.array_equal(y.any(1), two[r])
    aux = np.dstack([ROLE[col, :, :3], np.broadcast_to(TIME[clock, None], (len(r), 50, 2))])
    out = {}
    print(len(r), y.sum())
    for tag in ("roster", "duel", "motion", "cue", "stale", "shuffle"):
        x = gpu(np.dstack([inputs(f, arc, tag)[r], aux]))
        for split in SPLITS:
            tr = b[split + "_tr"][:, r]
            w = [
                solve(x, gpu(mask), gpu(y), part).cpu().numpy()[:, :, 0]
                for part in np.array_split(tr, (len(tr) + 3) // 4)
            ]
            out[split + "_" + tag] = np.vstack(w)
        print(tag)
    np.savez(store("branch"), **out)


if __name__ == "__main__":
    main()
