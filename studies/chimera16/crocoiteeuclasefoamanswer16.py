"""Conditional second gun kill models with a time budget and post-victim helper controls."""

import numpy as np
from crocoiteeuclasearcbranch16 import ALLOW, ROLE, G, V
from crocoiteeuclasefoamtime16 import SPLITS, ember, gpu, load, solve, store

MODES = ("constant", "clock", "motion", "sight", "wrong", "stale", "helper", "sync")


def data():
    with np.load(ember("pair")) as f:
        f = dict(f)
    with np.load(store("field")) as h:
        f.update(dict(h))
    return f


def inputs(f, r, j, name):
    # One row per possible first kill. Candidate second shooters are columns.
    allow = f["mask"][r] & ALLOW[j]
    role = ROLE[j, :, :3].astype(float)
    x = [f["state"][r], role * 2, f["action"][r], f["edge"][r], f["geometry"][r, :, :7]]
    if name in ("constant", "clock"):
        return np.dstack(x)
    x.append(f["motion"][r])
    if name == "motion":
        return np.dstack(x)
    x.append(f["sense"][r])
    if name == "sight":
        return np.dstack(x)
    choice = np.broadcast_to(np.arange(50), allow.shape)
    if name == "wrong":
        # Next living teammate after removing the hypothetical victim.
        for step in range(4, 0, -1):
            alt = 5 * V + (G + step) % 5
            choice = np.where(allow[:, alt], alt, choice)
    k = "stale" if name == "stale" else "aim"
    row = np.arange(len(r))[:, None]
    # Remove the hypothetical first victim from incoming support.
    fallen = V[j, None]

    def incoming(target):
        pair = 5 * target + fallen % 5
        return f[k][r[:, None], pair] * (fallen // 5 != target // 5)

    help = f[k + "help"][r] - np.stack([incoming(G), incoming(V)], 2)
    assert help[allow].min() > -1e-6
    a = f["action"][r][row, choice, :8]
    lock = f[k][r][row, choice]
    reply = role[:, :, 0]
    x.extend([help[row, choice], lock, reply * lock, reply[:, :, None] * a])
    if name == "sync":
        victim = f["action"][r, j, 8:]
        hitter = f["action"][r, j, :8]
        x.extend(
            [
                reply[:, :, None] * a[:, :, 4:] * victim[:, None, :4],
                reply[:, :, None] * a[:, :, 4:] * hitter[:, None, :4],
                a[:, :, 4:] * lock[:, :, None],
            ]
        )
    return np.dstack(x)


def clock(t):
    left = 5.5 - t
    return np.stack([np.log(left / 3), t == 0, t == 5], 1)


def main():
    b, _, _, _ = load()
    f = data()
    r, j = np.where(f["y"] & f["keep"][:, None])
    t = (f["times"][r, 0] - 1) // 32
    mask = gpu(f["mask"][r] & ALLOW[j])
    y = gpu(f["follow"][r])
    out = {}
    for name in MODES:
        x = inputs(f, r, j, name)
        if name != "constant":
            x = np.dstack(
                [x, np.broadcast_to(clock(t)[:, None, :], (*x.shape[:2], 3)), clock(t)[:, None, :1] * ROLE[j, :, :3]]
            )
        a = gpu(x)
        for split in SPLITS:
            tr = b[split + "_tr"][:, r]
            weights = np.vstack(
                [solve(a, mask, y, part).cpu().numpy()[:, :, 0] for part in np.array_split(tr, (len(tr) + 5) // 6)]
            )
            out[split + "_" + name] = weights
        print(name)
    np.savez(store("answer"), **out)


if __name__ == "__main__":
    main()
