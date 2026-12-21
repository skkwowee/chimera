"""Conditional first side on frozen gaplanes pairs. Held development folds.
Readiness is a replay proxy: coarse item bucket, positive clip and not
reloading, no equip or recoil timer. Switches are changes of coarse class
at half-second samples. Permutation moves whole histories to the next
living teammate (singletons unchanged). No later event used for selection.
"""

import numpy as np
from gappairside16 import directional, evaluate, pairs
from history16 import OUT, development, load_forecasts


def readiness(h, r, i, j):
    item, ammo, reload = np.load(OUT / "readystate-local.npy").transpose(3, 0, 2, 1)
    gun = item >= 4
    ready = gun & (ammo > 0) & (reload == 0)
    switched = item[:, :, 1:] != item[:, :, :-1]
    now = np.stack(
        [item[:, :, -1] == q for q in range(5)]
        + [
            ready[:, :, -1],
            reload[:, :, -1] == 1,
            gun[:, :, -1] & (ammo[:, :, -1] <= 0),
            ammo[:, :, -1].clip(0, 40) / 40,
            gun[:, :, -1] & (ammo[:, :, -1] > 0) & (ammo[:, :, -1] <= 3),
        ],
        axis=2,
    ).astype("f")
    seq = np.stack(
        [
            switched[:, :, -1],
            switched.sum(2),
            ready[:, :, -2],
            ready[:, :, :-1].mean(2),
            ready[:, :, -1] & ~ready[:, :, -2],
            (reload[:, :, :-1] == 1).any(2),
        ],
        axis=2,
    ).astype("f")
    live = h[:, -1, :, 5] > 0
    peer = np.arange(10)[None, :].repeat(len(h), axis=0)
    for a in range(10):
        for b in range(4, 0, -1):
            q = a // 5 * 5 + (a + b) % 5
            peer[live[:, q], a] = q
    assert live[r, peer[r, i]].all() and live[r, peer[r, j]].all()
    full = np.concatenate([now, seq], axis=2)
    return dict(
        now=now[r, i] - now[r, j], history=full[r, i] - full[r, j], peer=full[r, peer[r, i]] - full[r, peer[r, j]]
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, tick = pairs(h, n)
    base = directional(h, r, i, j)["forward"]
    forms = {"forward": base, **{key: np.c_[base, v] for key, v in readiness(h, r, i, j).items()}}
    refs = {k: ["forward", "now", "peer"] if k == "history" else ["forward"] for k in forms}
    out = evaluate(d, n, r, i, j, tick, forms, refs, "gapreadyfirst")
    out.to_csv(OUT / "gapreadyfirst.csv", index=False)
    print(out.query("task=='first_side' and (model=='history' or ref==model)").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
