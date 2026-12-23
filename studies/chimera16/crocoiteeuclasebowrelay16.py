"""Learn whether the actors in a hypothetical first duel connect to a second duel."""

import numpy as np
from crocoiteeuclasearcbranch16 import (
    ALLOW,
    ROLE,
    SPLITS,
    TIME,
    G,
    V,
    gpu,
    inputs,
    load,
    order,
    path,
    prior,
    solve,
)
from crocoiteeuclasearcbranch16 import store as arc
from crocoiteeuclasebownet16 import store
from crocoiteeuclasejaspercue16 import rotate

TAGS = ("early", "both", "wrong", "spatial", "relay", "fake", "lag", "response")


def links(b, z):
    data = {}
    for tick in (16, 32):
        x = z["x"][b["s"], np.where(z["off"] == tick)[0].item(), :, :3]
        data[tick] = np.exp(-np.linalg.norm(x[:, None] - x[:, :, None], axis=3) / 500)
    data["rot"] = rotate(b["alive"])
    return data


def base(f, a, key):
    x = inputs(f, a, "motion")
    early = f["32_stale"][:, :, [0, 1, 4, 5, 8, 9, 12, 13]]
    now = f["32_cue"][:, :, [0, 1, 4, 5, 8, 9, 12, 13]]
    if key == "wrong":
        now = f["32_shuffle"][:, :, [0, 1, 4, 5, 8, 9, 12, 13]]
    if key == "early":
        return np.dstack([x, early])
    if key in ("both", "wrong"):
        return np.dstack([x, early, now])
    return x


def extra(f, data, r, c, key):
    if key in ("early", "both", "wrong"):
        return np.empty((len(r), 50, 0))
    t = 16 if key == "lag" else 32
    k = str(t) + "_"
    g, v = G[c], V[c]
    if key == "fake":
        g = data["rot"][r, g]
        v = data["rot"][r, v]

    def dist(i, j):
        return data[t][r, i][:, j]

    near = [dist(i, j) for i in (g, v) for j in (G, V)]
    if key == "spatial":
        return np.stack(near, 2)
    # Choose the member of the proposed second fight on each side of the first.
    opp = np.where(g[:, None] // 5 != G // 5, G, V)
    team = np.where(g[:, None] // 5 == G // 5, G, V)
    p = opp * 5 + g[:, None] % 5
    q = v[:, None] * 5 + team % 5

    def take(name, j):
        return f[k + name][r[:, None], j]

    rel = []
    for j in (p, q):
        rel.extend([take("range", j)[:, :, 2:4], take("aim", j)[:, :, :2], take("lead", j)[:, :, :2]])
        if key == "response":
            rel.extend([take("motion", j)[:, :, :2], take("cue", j)[:, :, [2, 3, 6, 7, 10, 11, 14, 15]]])
    return np.dstack([*near, *rel])


def main():
    b, z, _, _ = load()
    data = links(b, z)
    with np.load(path("data")) as a:
        valid = a["32_valid"]
    with np.load(prior("data")) as f:
        f = dict(f)
    with np.load(arc("data")) as a:
        bank = dict(a)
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
    for tag in TAGS:
        x = gpu(np.dstack([base(f, bank, tag)[r], extra(f, data, r, col, tag), aux]))
        for split in SPLITS:
            tr = b[split + "_tr"][:, r]
            w = [
                solve(x, gpu(mask), gpu(y), part).cpu().numpy()[:, :, 0]
                for part in np.array_split(tr, (len(tr) + 3) // 4)
            ]
            out[split + "_" + tag] = np.vstack(w)
        print(tag)
    np.savez(store("relay"), **out)


if __name__ == "__main__":
    main()
