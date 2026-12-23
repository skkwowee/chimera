"""Partially pool the first and second gun-death models within each training fold."""

import numpy as np
from crocoiteeuclasebowrelay16 import (
    ALLOW,
    ROLE,
    SPLITS,
    TIME,
    G,
    V,
    arc,
    base,
    gpu,
    load,
    order,
    path,
    prior,
    solve,
    store,
)

SHARE = {"shared": 0.0, "partial": 0.5, "late": 0.5, "move": 0.5}


def features(f, bank, key):
    return base(f, bank, {"late": "both", "move": "spatial"}.get(key, "early"))


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as a:
        valid = a["32_valid"] & a["ok"]
    with np.load(prior("data")) as f:
        f = dict(f)
    with np.load(arc("data")) as a:
        bank = dict(a)
    victim, gun, t, two, tie = order(b)
    r = np.flatnonzero(valid & ~tie & (t[:, 0] <= 128))
    col = victim[r, 0] * 5 + gun[r, 0] % 5
    clock = (t[r, 0] - 33) // 32
    mask = f["mask"][r] & ALLOW[col]
    y = (victim[r, 1, None] == V) & (gun[r, 1, None] == G) & two[r, None]
    aux = np.dstack([ROLE[col, :, :3], np.broadcast_to(TIME[clock, None], (len(r), 50, 2))])
    out = {}
    for name, scale in SHARE.items():
        feat = features(f, bank, name)
        rows = np.r_[np.flatnonzero(valid), r]
        n = len(rows) - len(r)
        m = np.vstack([f["mask"][rows[:n]], mask])
        target = np.vstack([f["y"][rows[:n]], y])
        data = feat[rows].copy()
        size = data.shape[2]
        indicator = np.zeros((*data.shape[:2], 1))
        indicator[n:] = 3
        spec = data[:, :, 1:] * (indicator / 3) * scale
        data = np.dstack([data, indicator, spec])
        x = gpu(np.dstack([data, np.pad(aux, ((n, 0), (0, 0), (0, 0)))]))
        for split in SPLITS:
            tr = b[split + "_tr"][:, rows]
            w = np.vstack(
                [
                    solve(x, gpu(m), gpu(target), part).cpu().numpy()[:, :, 0]
                    for part in np.array_split(tr, (len(tr) + 3) // 4)
                ]
            )
            w[:, 0] += 3 * w[:, size]
            w[:, 1:size] += scale * w[:, size + 1 : -5]
            out[split + "_" + name] = np.c_[w[:, :size], w[:, -5:]]
        print(name)
    np.savez(store("share"), **out)


if __name__ == "__main__":
    main()
