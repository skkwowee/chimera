"""Fixed-read quiet-player gun starts and first directed damage before round end."""

import numpy as np
from crocoiteeuclaselumenrisk16 import drift, ledger, load, markers, raw, rotate
from crocoiteeuclasemeritfactor16 import OUT, lumen, store


def clocks(b, z, q):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, g, h, gun, kind, damage = f["events"].T
    u = b["s"][q]
    ids = z["r"][u].astype(np.int64)
    read = z["t"][u] + 224
    end = z["remaining"][u] - 224
    valid = (gun == 1) & (g >= 0) & (g < 10)
    actor = (ids[:, None] * 100 + np.arange(10)) * 10**7 + read[:, None]
    fire = valid & (kind == 2)
    keys = np.r_[-(10**17), np.sort((r[fire].astype(np.int64) * 100 + g[fire]) * 10**7 + t[fire]), 10**17]
    idx = np.searchsorted(keys, actor, "right")
    age = actor - keys[idx - 1]
    nextshot = keys[idx] - actor
    ok = valid & (h >= 0) & (h < 10) & (g // 5 != h // 5) & (kind == 0) & (damage > 0)
    keys = np.r_[np.sort((r[ok].astype(np.int64) * 100 + 10 * g[ok] + h[ok]) * 10**7 + t[ok]), 10**17]
    pair = (ids[:, None, None] * 100 + 10 * np.arange(10)[:, None] + np.arange(10)) * 10**7 + read[:, None, None]
    future = keys[np.searchsorted(keys, pair, "right")] - pair
    return age, np.where(nextshot <= end[:, None], nextshot, 9999), np.where(future <= end[:, None, None], future, 9999)


def field(s, i, j, perm=None):
    xyz = s["xyz"]
    delta = xyz[i] - xyz[i, j, None]
    dist = np.linalg.norm(delta, axis=2).clip(1)
    head = s["axis"][i, j if perm is None else perm[i, j]]
    err = np.arccos(((delta * head[:, None]).sum(2) / dist).clip(-1, 1))
    focus = np.exp(-err * 7)
    tight = np.exp(-err * 30)
    seen = s["view"][i, j]
    veil = s["veil"][i, j]
    clear = 1 - (s["remain"][i, j, None] / 2).clip(0, 1)
    decay = np.exp(-s["age"][i, None] / 96)
    return (
        np.stack([np.exp(-dist / 850), seen, veil, focus, tight, seen * focus, seen * tight, seen * focus * clear], 2)
        * decay[:, :, None]
    )


def main():
    b, z, d, _ = load()
    with np.load(lumen("snap")) as a:
        q = a["q"]
        s = raw(a, "all", 0)
        old = raw(a, "all", 16)
    with np.load(drift("clock")) as f:
        c = dict(f)
    row, slot, x, opt = markers(b, z, c, 192, ledger(b, z))
    live = np.zeros((len(q), 10), bool)
    ix = np.searchsorted(q, row)
    live[ix, slot] = True
    age, shot, hits = clocks(b, z, q)
    perm = rotate(live)
    selected = age[ix, slot] > 32
    i, j = ix[selected], slot[selected]
    mask = live[i] & (np.arange(10) // 5 != j[:, None] // 5)
    assert mask.any(1).all()
    lag = hits[i, j]
    first = lag.min(1)
    order = (lag == first[:, None]) & (first[:, None] <= 64)
    assert not (order & ~mask).any()

    def expand(a):
        v = np.zeros((len(q), 10, a.shape[1]))
        v[ix, slot] = a
        return v

    cue = expand(opt["all"][:, ::3])
    state = expand(x[:, :7])
    disp = np.linalg.norm(s["xyz"] - old["xyz"], axis=2).clip(0, 200) / 100
    snap = s["x"][i, j]
    at = s["age"][i]
    base = np.c_[
        x[selected],
        opt["all"][selected],
        np.log1p(age[i, j].clip(max=256)),
        at / 192,
        at <= 8,
        at <= 32,
        s["shot"][i],
        snap[:, 8] > 0,
        snap[:, 9:12],
        s["remain"][i, j],
        disp[i, j],
    ]
    enemy = np.concatenate([state[i, :, 3:], cue[i], disp[i, :, None]], 2)
    print(
        len(i),
        len(np.unique(i)),
        (shot[i, j] <= 8).sum(),
        (first <= 32).sum(),
        (first <= 64).sum(),
        (order.sum(1) > 1).sum(),
        (j != perm[i, j]).sum(),
    )
    np.savez(
        store("quiet"),
        q=q,
        i=i,
        j=j,
        shot=shot[i, j],
        time=first,
        order=order,
        mask=mask,
        rot=j != perm[i, j],
        age=at,
        base=base,
        enemy=enemy,
        team=cue[i],
        aim=field(s, i, j),
        wrong=field(s, i, j, perm),
        lag=field(old, i, j),
    )


if __name__ == "__main__":
    main()
