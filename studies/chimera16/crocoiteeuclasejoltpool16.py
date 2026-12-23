"""Construct four preplant landmark panels at fixed times after the Drift freeze."""

import numpy as np
from crocoiteeuclasedriftclock16 import DELAYS
from crocoiteeuclasedriftclock16 import store as drift
from crocoiteeuclasedriftslot16 import ledger, markers, rotate
from crocoiteeuclasejoltside16 import G, V, data, load, store
from crocoiteeuclasesablenet16 import local


def lookup(b, z, delay):
    base = z["r"].astype(np.int64) * 10**7 + z["t"]
    read = base[b["s"]] + 32 + delay
    offsets = z["off"]
    candidates = np.flatnonzero(offsets >= 0)
    keys = base[:, None] + offsets[candidates]
    order = np.argsort(keys.ravel(), kind="stable")
    found = order[np.searchsorted(keys.ravel()[order], read, "right") - 1]
    a, h = np.unravel_index(found, keys.shape)
    lag = read - keys[a, h]
    assert np.array_equal(z["r"][a], z["r"][b["s"]])
    assert lag.min() >= 0 and lag.max() <= delay
    return a, candidates[h], lag


def panel(b, z, c, count, delay, bank):
    live = c[str(delay) + "_live"]
    a, h, age = lookup(b, z, delay)
    u = b["s"]
    row, slot, base, options = markers(b, z, c, delay, count)

    def expand(v):
        out = np.zeros((len(u), 10, v.shape[1]))
        out[row, slot] = v
        return out

    alive = np.zeros((len(u), 10), bool)
    alive[row, slot] = True
    state = expand(base[:, :7])
    act = expand(options["all"][:, ::3])
    pos = np.full(len(z["t"]), -1)
    pos[u] = np.arange(len(u))
    off = z["off"][h]
    np.testing.assert_array_equal(off, z["hs"][h - 1])
    x = z["x"][a, h].astype(float)
    earlier = z["x"][a, np.searchsorted(z["off"], off - 8)].astype(float)
    remain = np.zeros_like(x[:, :, 14])
    for k in np.unique(off):
        use = (off == k) & (pos[a] >= 0)
        remain[use] = bank[str(k) + "_remain"][pos[a[use]]]
    clear = 1 - (remain / 2).clip(0, 1)
    coord = x[:, :, :3].copy()
    coord[:, :, 2] += 64 - 18 * x[:, :, 11]
    rel = coord[:, V] - coord[:, G]
    dist = np.linalg.norm(rel, axis=2).clip(1)
    near = np.exp(-dist / 850)

    def focus(q):
        yaw, pitch = np.deg2rad(q[:, :, 3:5]).transpose(2, 0, 1)
        axis = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
        return np.exp(-np.arccos(((axis[:, G] * rel).sum(2) / dist).clip(-1, 1)) * 7)

    aim = focus(x)
    old = focus(earlier)
    view = z["view"][a, h - 1][:, G, V]
    smoke = z["veil"][a, h - 1][:, G, V]
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    mask = alive[:, G] & alive[:, V]
    decay = np.exp(-age[:, None] / 96) * mask
    perm = rotate(alive)
    ix = np.arange(len(a))[:, None]
    hp = state[:, :, 3]
    gear = state[:, :, 4]
    armor = state[:, :, 5]

    def signed(q):
        p = q.astype(float)
        return np.c_[p[:, :5].sum(1) - p[:, 5:].sum(1), p[:, :5].max(1) - p[:, 5:].max(1)]

    def team(*items):
        return np.hstack([signed(v) for v in items])

    def pressure(*items):
        return -team(*[(v * decay).reshape(len(a), 10, 5).max(2) for v in items])

    n = alive.reshape(-1, 2, 5).sum(2)
    stock = np.c_[
        n[:, 0] - n[:, 1], np.log1p(n[:, 0]) - np.log1p(n[:, 1]), team(hp, gear, armor, np.sqrt(hp), hp * gear)
    ]
    activity = team(*act.transpose(2, 0, 1))
    lock = aim * view * clear[:, G]
    geo = pressure(aim, lock, lock * ready[:, G], aim * near, (aim - old).clip(0), aim * smoke)

    def linked(v):
        return pressure(
            aim * v[:, V, 0],
            aim * v[:, V, 1],
            lock * v[:, G, 5],
            (aim - old) * v[:, V, 1],
            v[:, G, 5] * near,
            v[:, G, 7] * near,
            v[:, G, 5] * hp[:, G],
            v[:, G, 0] * v[:, G, 5],
        )

    # H covers V against G. Downweight H if a different attacker has it lined up.
    threat = (lock * ready[:, G] * mask).reshape(len(a), 10, 5)
    ally = np.arange(5)[None, :] + 5 * (V[:, None] // 5)
    defended = np.zeros_like(near)
    cover = np.zeros_like(near)
    fake = np.zeros_like(near)
    for hslot in ally.T:
        legal = alive[:, hslot] & (hslot != V)
        support = threat[:, G, hslot % 5] * legal
        blocked = (threat[:, hslot, :] * (np.arange(5) != G[None, :, None] % 5)).max(2)
        wrong = (threat[ix, perm[:, hslot]] * (np.arange(5) != G[None, :, None] % 5)).max(2)
        cover = np.maximum(cover, support)
        defended = np.maximum(defended, support * (1 - blocked))
        fake = np.maximum(fake, support * (1 - wrong))

    def guard(v):
        return pressure(v, v * aim, v * act[:, V, 5])

    lag = np.where(c["lag"] > delay, c["lag"] - delay, 999999)
    t = lag.min(1)
    hit = (t <= 192) & ((lag == t[:, None]).sum(1) == 1) & live
    return dict(
        live=live,
        hit=hit,
        side=lag.argmin(1) >= 5,
        t=t,
        stock=stock,
        activity=activity,
        geometry=geo,
        link=linked(act),
        wrong=linked(act[ix, perm]),
        reverse=linked(act[:, :, [4, 5, 6, 7, 0, 1, 2, 3]]),
        cover=guard(cover),
        guard=guard(defended),
        fake=guard(fake),
    )


def main():
    b, z, _, _ = load()
    f = data()
    with np.load(drift("clock")) as c:
        c = dict(c)
    count = ledger(b, z)
    out = {}
    with np.load(local("data")) as bank:
        for delay in DELAYS:
            d = panel(b, z, c, count, delay, bank)
            if delay == 192:
                good = f["keep"]
                np.testing.assert_array_equal(d["hit"][good], f["y"].any(1)[good])
                ix = d["hit"] & good
                np.testing.assert_array_equal(d["side"][ix], f["y"][ix, 25:].any(1))
            for k, v in d.items():
                out[str(delay) + "_" + k] = v
            print(delay, d["live"].sum(), d["hit"].sum())
    np.savez(store("pool"), **out)


if __name__ == "__main__":
    main()
