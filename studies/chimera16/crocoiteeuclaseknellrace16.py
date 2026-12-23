"""Latest recent damaging pair with both players alive, and next positive gun-hit race."""

import numpy as np
from crocoiteeuclasejoltpool16 import DELAYS, G, V, local, lookup, rotate
from crocoiteeuclaseknellprice16 import OUT, drift, ledger, load, markers, store


def events(b, z):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, g, v, gun, kind, dmg = f["events"].T
    valid = (g >= 0) & (g < 10) & (v >= 0) & (v < 10) & (v // 5 != g // 5) & (gun == 1) & (kind == 0) & (dmg > 0)
    keys = (r[valid].astype(np.int64) * 100 + g[valid] * 10 + v[valid]) * 10**7 + t[valid]
    order = np.argsort(keys)
    keys = np.r_[-(10**17), keys[order], 10**17]
    damage = np.r_[0, dmg[valid][order], 0]
    u = b["s"]
    pair = (z["r"][u, None].astype(np.int64) * 100 + G * 10 + V) * 10**7 + z["t"][u, None]

    def read(t):
        idx = np.searchsorted(keys, pair + t, "right")
        return pair + t - keys[idx - 1], keys[idx] - pair - t, damage[idx - 1]

    return read


def panel(b, z, c, count, read, delay, bank):
    tick = delay + 32
    i, j, base, options = markers(b, z, c, delay, count)
    u = b["s"]
    n = len(u)
    live = np.zeros((n, 10), bool)
    live[i, j] = True
    past, future, size = read(tick)
    legal = live[:, G] & live[:, V]
    age = np.where(legal, past, 9999)
    key = age.min(1)
    sel = np.flatnonzero((key < 32) & ((age == key[:, None]).sum(1) == 1))
    k = key[sel]
    pair = age[sel].argmin(1)
    g, v = G[pair], V[pair]
    involved = (g[:, None] == G) | (g[:, None] == V) | (v[:, None] == V)
    nextlag = np.where(involved & legal[sel], future[sel], 9999)
    first = nextlag.min(1)
    first = np.where(first <= z["remaining"][u[sel]] - tick, first, 9999)
    label = nextlag.argmin(1)
    a, h = G[label], V[label]
    # quiet, repeated hit, victim answers, teammate answers, switch, other hits victim, tie
    result = np.select(
        [first > 96, (nextlag == first[:, None]).sum(1) > 1, label == pair, (h == g) & (a == v), h == g, a == g],
        [0, 6, 1, 2, 3, 4],
        default=5,
    )

    def expand(val):
        x = np.zeros((n, 10, val.shape[1]))
        x[i, j] = val
        return x[sel]

    state = expand(base[:, :7])
    act = expand(options["all"][:, ::3])
    r = np.arange(len(sel))
    lm = live[sel]
    other = lm & (np.arange(10) // 5 == v[:, None] // 5) & (np.arange(10) != v[:, None])

    def pool(q):
        return (q * other[:, :, None]).sum(1)

    stock = np.c_[state[r, g], state[r, v, 3:], k / 32, size[sel, pair] / 100, k < 5, k < 16]

    def roles(q):
        return np.c_[q[r, g], q[r, v], pool(q)]

    loc, idx, lag = lookup(b, z, delay)
    pos = np.full(len(z["t"]), -1)
    pos[u] = np.arange(n)
    loc, idx, lag = loc[sel], idx[sel], lag[sel]
    x = z["x"][loc, idx].astype(float)
    xyz = x[:, :, :3].copy()
    xyz[:, :, 2] += 64 - 18 * x[:, :, 11]
    remain = np.zeros_like(x[:, :, 14])
    for off in np.unique(z["off"][idx]):
        use = (z["off"][idx] == off) & (pos[loc] >= 0)
        remain[use] = bank[str(off) + "_remain"][pos[loc[use]]]
    rot = rotate(lm)

    def face(target):
        rel = xyz[r, target, None] - xyz
        dist = np.linalg.norm(rel, axis=2).clip(1)

        def aim(q):
            yaw, pitch = np.deg2rad(q[:, :, 3:5]).transpose(2, 0, 1)
            axis = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
            return np.exp(-np.arccos(((axis * rel).sum(2) / dist).clip(-1, 1)) * 7)

        focus = aim(x)
        old = aim(z["x"][loc, idx - 1].astype(float))
        view = z["view"][loc, idx - 1][r, :, target]
        smoke = z["veil"][loc, idx - 1][r, :, target]
        lock = focus * view * (1 - (remain / 2).clip(0, 1))
        return np.stack(
            [np.exp(-dist / 850), focus, lock, focus * smoke, focus - old, lock * act[:, :, 5]], 2
        ) * np.exp(-lag[:, None, None] / 96)

    toward = face(g)

    def geo(q):
        return np.c_[q[r, v], (q * other[:, :, None]).max(1), face(v)[r, g], lag / 320]

    after = np.column_stack([key.clip(0, 32)])

    def signals(start, end):
        return (
            np.stack(
                [
                    np.minimum(count(tag, start, end)[sel] / scale, 1)
                    for tag, scale in (("shot", 3), ("step", 1), ("give", 60), ("hurt", 60))
                ],
                2,
            )
            * lm[:, :, None]
        )

    post = signals(tick - after, tick)
    before = signals(tick - after - 16, tick - after - 1)

    def ordered(q, w):
        return np.c_[
            roles(q),
            roles(w),
            q[r, v, 0] * w[r, g, 0],
            q[r, g, 0] * pool(w)[:, 0],
            (toward[:, :, 2] * w[:, :, 0] * other).max(1),
        ]

    return dict(
        source=sel,
        delay=np.full(len(sel), delay),
        g=g,
        v=v,
        age=k,
        time=first,
        label=result,
        actor=a,
        lag=lag,
        stock=stock,
        activity=roles(act),
        walk=roles(act[:, :, [0, 4]]),
        geo=geo(toward),
        rotate=geo(toward[r[:, None], rot]),
        ordered=ordered(before, post),
        wrong=ordered(before, post[r[:, None], rot]),
        reverse=ordered(post, before),
    )


def main():
    b, z, _, _ = load()
    with np.load(drift("clock")) as f:
        c = dict(f)
    count = ledger(b, z)
    read = events(b, z)
    with np.load(local("data")) as bank:
        rows = [panel(b, z, c, count, read, t, bank) for t in DELAYS]
    out = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
    for t in DELAYS:
        print(t, np.bincount(out["label"][out["delay"] == t], minlength=7))
    np.savez(store("race"), **out)


if __name__ == "__main__":
    main()
