"""Retrospective line and combat checks at the actual sampled departure tick."""

import numpy as np
from competition16 import degrees
from crocoiteeuclasevanesector16 import OUT, data, read, store
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("leave", store)
    at = np.where(s["leave"] <= 64)[0]
    i, j, h = [s[z][at] for z in ["i", "j", "h"]]
    delay = s["leave"][at]
    r = n["r"][i]
    tick = n["tick"][i] + delay
    x = n["future"][i, delay // 8 - 1]
    pose = np.zeros((len(i), 10, 14), "f")
    pose[:, :, :5] = x[:, :, 2:7]
    pose[:, :, 5] = x[:, :, 0]
    pose[:, :, 11] = x[:, :, 7]
    assert (x[np.arange(len(i)), j, 0] > 0).all()
    wall, smoke = rays(d.iloc[r].reset_index(drop=True), pose, (n["elapsed"][i] + delay) / 64)
    archive = np.vstack([np.load(ROOT / f"{t}_{m}.npy") for t, m in d.groupby(["series", "demo"]).indices])
    duration, age, _, _ = clock(dict(r=r, tick=tick + 1), archive, 0)
    flash = duration - age / 64 > 0
    z = np.arange(len(i))
    aim = degrees(pose)

    def toward(q):
        return q[z, :, h]

    live = x[:, :, 0] > 0
    friend = live & (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    aligned = friend & (toward(aim) <= 15)
    ready = aligned & toward(wall) & ~toward(smoke) & ~flash
    helper = s["helper"][at]
    actor = aim[z, j, h] > 20
    actual = ready.any(1) & actor
    named = actor & (helper >= 0) & ready[z, helper]
    rev = wall[z, h, j] & ~smoke[z, h, j] & ~flash[z, h]
    with np.load(OUT / "popfire-local.npz") as log:
        rows = log["events"]
    rr, t, g, v, gun, kind, dmg = rows.T
    ok = (g >= 0) & (v >= 0) & (g // 5 != v // 5) & (gun == 1) & (kind == 0) & (dmg > 0)
    keys = np.sort((rr[ok].astype(np.int64) * 100 + g[ok] * 10 + v[ok]) * 10**7 + t[ok])

    def first(att, victim):
        start = (r[:, None] * 100 + att * 10 + victim) * 10**7 + tick[:, None]
        return np.minimum(9999, np.r_[keys, 10**17][np.searchsorted(keys, start, "right")] - start)

    outgoing = first(np.arange(10), h[:, None])
    incoming = first(h[:, None], np.arange(10))
    support = np.where(friend, outgoing, 9999).min(1)
    hurt = incoming[z, j]
    danger = incoming.min(1)
    print(
        len(at),
        actor.sum(),
        aligned.any(1).sum(),
        actual.sum(),
        named.sum(),
        rev.sum(),
        (support <= 128).sum(),
        (hurt <= 128).sum(),
    )
    np.savez(
        store("verify"),
        at=at,
        actor=actor,
        aligned=aligned.any(1),
        actual=actual,
        named=named,
        rev=rev,
        support=support,
        hurt=hurt,
        danger=danger,
    )


if __name__ == "__main__":
    main()
