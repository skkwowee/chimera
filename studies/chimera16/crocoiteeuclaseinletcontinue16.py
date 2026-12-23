"""Estimate which hypothetical first kills have a second, before observing the first."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclaseinlethelper16 import ALLOW, SPLITS, G, T, V, bank, data, load, store
from scipy.special import expit

TAGS = ("stock", "tempo", "reach", "sight", "sync", "wrong")


def fields(f, h, r, j):
    ix = r[:, None]
    legal = f["mask"][ix, T] & ALLOW[j][:, T]
    mate = np.where(V[j, None] < 5, G[T], V[T])
    foe = np.where(V[j, None] < 5, V[T], G[T])
    role = foe == G[j, None]
    a = 5 * foe + mate % 5
    b = 5 * mate + foe % 5

    def agg(v):
        q = v * legal
        return np.c_[q.max(1), (q * role).max(1), (q * ~role).max(1)]

    state = f["state"][r, j]
    stock = np.c_[state[:, 1:], legal.sum(1)]
    tempo = np.c_[stock, f["action"][r, j], f["edge"][r, j, :4]]
    for key in ("action", "wrong"):
        fire = f[key][ix, a, 5]
        step = f[key][ix, a, 4]
        damage = f[key][ix, a, 7]
        threat = f[key][ix, b, 5]
        near = h["near"][ix, a] * h["decay"][r]
        spread = (
            np.exp(-np.linalg.norm(h["point"][ix, mate] - h["point"][ix, V[j, None]], axis=2) / 650) * h["decay"][r]
        )
        focus = h["focus"][ix, a] * h["decay"][r]
        clear = h["clarity"][ix, a] * h["view"][ix, a]
        reach = np.c_[tempo, agg(near), agg(spread), agg(fire), agg(step), agg(damage), agg(threat)]
        sight = np.c_[
            reach, agg(focus), agg(focus * clear), agg(h["smoke"][ix, a] * near), agg(h["focus"][ix, b] * near)
        ]
        sync = np.c_[
            sight,
            agg(fire * focus),
            agg(step * near),
            agg(damage * spread),
            agg(fire * threat),
            agg(fire * f[key][r, j, 1, None]),
        ]
        if key == "action":
            out = dict(stock=stock, tempo=tempo, reach=reach, sight=sight, sync=sync)
        else:
            out["wrong"] = sync
    return out


def main():
    b, _, _, _ = load()
    f = data()
    h = bank()
    r, j = np.where(f["y"] & f["keep"][:, None])
    good = (f["mask"][r] & ALLOW[j]).any(1)
    r, j = r[good], j[good]
    y = f["follow"][r].any(1)
    assert y.sum() == 573
    fitted = {}
    for tag, x in fields(f, h, r, j).items():
        for split in SPLITS:
            fitted[split + "_" + tag] = fit(x, y, b[split + "_tr"][:, r], 120)
    print(len(r), y.sum())
    q, p = np.where(f["mask"])
    out = {k: np.zeros_like(f["mask"], float) for k in fitted}
    folds = {s: b[s + "_te"].argmax(0) for s in SPLITS}
    for start in range(0, len(q), 2048):
        i, l = q[start : start + 2048], p[start : start + 2048]
        legal = (f["mask"][i] & ALLOW[l]).any(1)
        for tag, x in fields(f, h, i, l).items():
            for split in SPLITS:
                k = split + "_" + tag
                w = fitted[k][folds[split][i]]
                out[k][i, l] = expit(w[:, 0] + (w[:, 1:] * x).sum(1)) * legal
    np.savez(store("continue"), **out)


if __name__ == "__main__":
    main()
