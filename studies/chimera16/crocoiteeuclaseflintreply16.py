"""Re-anchor after damage. Test victim readiness separately from prior firing."""

import numpy as np
from crocoiteeuclasecleatcount16 import folds, predict
from crocoiteeuclaseflintpose16 import OUT, data, read, store


def main():
    b, d, src, n, f, a, count, route = data()
    e = read("events", store)
    s = read("pose", store)
    ray = read("ray", store)
    t = e["hit"]
    key = np.c_[s["r"], s["tick"] + t, s["j"], s["h"]]
    row = np.where((t <= 128) & (e["death"] > t) & (e["actor"] > t))[0]
    order = row[np.argsort(s["tick"][row], kind="stable")]
    u = order[np.unique(key[order], axis=0, return_index=True)[1]]
    i = s["i"][u]
    dt = t[u]
    # A firearm event does not identify who was targeted.
    with np.load(OUT / "popfire-local.npz") as z:
        r, when, g, v, gun, kind, dmg = z["events"].T
    fire = (kind == 2) & (gun == 1) & (g >= 0)
    keys = np.sort((r[fire].astype(np.int64) * 10 + g[fire]) * 10**7 + when[fire])

    def ago(actor):
        now = (s["r"][u].astype(np.int64) * 10 + actor) * 10**7 + s["tick"][u] + dt
        return np.minimum(9999, now - np.r_[-(10**17), keys][np.searchsorted(keys, now, "right")])

    warm = ago(s["h"][u])
    hit = s["pose"][u, dt]
    before = s["pose"][u, dt - 1]
    hp = hit[:, :, 0] / 100
    assert (hp > 0).all()
    dist = np.linalg.norm(hit[:, 0, 2:5] - hit[:, 1, 2:5], axis=1)
    base = np.c_[
        hp,
        (before[:, 1, 0] - hit[:, 1, 0]) / 100,
        dist / 1200,
        np.exp(-dist / 500),
        s["h"][u] >= 5,
        dt / 128,
        count[i],
        n["age"][i] / 2624,
    ]
    prior = np.c_[base, warm <= 8, warm <= 32, warm == 0, e["reverse"][u] <= dt, e["fire"][u] < dt]

    def angle(lag):
        sample = (dt - lag).clip(0)
        error = ray["angle"][u, sample, 1]
        return np.c_[
            error / 90,
            np.exp(-error / 8),
            ray["wall"][u, sample, 1],
            ray["screen"][u, sample, 1],
            s["flash"][u, sample, 1],
        ]

    reverse = e["reply"][u] - dt
    dead = e["death"][u] - dt
    targets = dict(
        returned=(reverse <= 64) & (reverse < dead),
        killed=(dead <= 64) & (dead < reverse),
        shot=e["respond"][u] - dt <= 64,
        win=b["win"][src[i]] == (s["h"][u] < 5),
    )
    out = dict(u=u, warm=warm, reverse=reverse, dead=dead, **targets)
    print(len(i), sum(warm > 16), sum(targets["returned"]), sum(targets["killed"]))
    for name, x in dict(
        base=base,
        prior=prior,
        impact=np.c_[prior, angle(0)],
        pre=np.c_[prior, angle(1)],
        lag=np.c_[prior, angle(16)],
        path=np.c_[prior, angle(16), angle(8), angle(0)],
    ).items():
        for k, tr, te in folds(b, src):
            for tag, y in targets.items():
                out[k + name + tag] = predict(x, y, tr[:, i], te[i], 40)
        print(name)
    np.savez(store("reply"), **out)


if __name__ == "__main__":
    main()
