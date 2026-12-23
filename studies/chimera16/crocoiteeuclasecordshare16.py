"""Partially pool the first and second gun-death models within each training fold."""

import numpy as np
from crocoiteeuclasebowrelay16 import ALLOW, ROLE, SPLITS, TIME, G, V, arc, base, gpu, load, order, path, prior, solve
from crocoiteeuclasezephyrscore16 import OUT


def store(tag):
    return OUT / ("crocoiteeuclasecord" + tag + "-local.npz")


SHARE = {
    "quarter": 0.25,
    "unit": 1.0,
    "double": 2.0,
    "recent": 0.5,
    "wrong": 0.5,
    "steps": 0.5,
    "shots": 0.5,
    "damage": 0.5,
}


def features(f, bank, key):
    x = base(f, bank, "early")
    if key in ("recent", "wrong"):
        flags = f["32_" + ("cue" if key == "recent" else "shuffle")][:, :, [0, 1, 4, 5, 8, 9, 12, 13]]
        return np.dstack([x[:, :, :-8], flags])
    if key in ("steps", "shots", "damage"):
        j = {"steps": [0, 1], "shots": [2, 3], "damage": [4, 5, 6, 7]}[key]
        return np.dstack([x[:, :, :-8], x[:, :, np.asarray(j) - 8]])
    return x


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
