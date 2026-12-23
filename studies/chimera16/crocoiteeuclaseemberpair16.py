"""Construct the first two ordered duels over three seconds with only past events as inputs."""

import numpy as np
from crocoiteeuclasearcbranch16 import ALLOW, G, V
from crocoiteeuclasedriftslot16 import ledger, markers, rotate
from crocoiteeuclaseemberhazard16 import OUT, drift, load, store
from crocoiteeuclasezenithnet16 import prior
from crocoiteeuclasezenithnet16 import store as zen

DELAY = 192


def main():
    b, z, _, _ = load()
    with np.load(drift("clock")) as f:
        c = dict(f)
    k = str(DELAY) + "_"
    count = ledger(b, z)
    row, slot, x, options = markers(b, z, c, DELAY, count)
    n = len(b["s"])
    live = np.zeros((n, 10), bool)
    live[row, slot] = True
    perm = rotate(live)
    idx = np.arange(n)[:, None]

    def field(v):
        a = np.zeros((n, 10, v.shape[1]), "f")
        a[row, slot] = v
        return a

    def both(a):
        return np.concatenate([a[:, G], a[:, V]], 2)

    base = field(x[:, :7])
    state = np.dstack([np.ones((n, 50)), both(base)])
    action = field(options["all"][:, ::3])
    react = field(options["response"][:, 24:])
    j = c[k + "new"]
    age = c[k + "age"]
    decay = np.exp(-age[:, None, None] / 64)
    with np.load(prior("data")) as data, np.load(zen("ray")) as ray:
        geometry = np.dstack(
            [
                data["32_range"][j][:, :, [0, 2, 4]],
                data["32_aim"][j][:, :, :2],
                ray["32_now"][j][:, :, [0, 4]],
                data["32_cover"][j][:, :, :2],
            ]
        )
    mask = live[:, V] & live[:, G]
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, _ = f["events"].T
    ix = b["s"]
    rid = z["r"][ix].astype(np.int64)
    read = z["t"][ix] + 32 + DELAY
    valid = (src >= 0) & (dst >= 0) & (gun == 1) & (src // 5 != dst // 5)
    damage = valid & (kind == 0)
    pairkey = (100 * rid[:, None] + 10 * G + V) * 10**7 + read[:, None]

    def contacts(u, v):
        keys = np.sort((100 * r[damage].astype(np.int64) + src[damage] * 10 + dst[damage]) * 10**7 + t[damage])
        return (np.searchsorted(keys, pairkey + v, "right") - np.searchsorted(keys, pairkey + u, "right")).clip(0, 1)

    early = contacts(-32, -16)
    late = contacts(-16, 0)
    rev = G * 5 + V % 5
    wrong = perm[:, V] * 5 + perm[:, G] % 5

    # Preserve each candidate's own flags and vary the directed edge.
    def edge(a, h):
        return np.dstack(
            [a, h, a[:, rev], h[:, rev], a * action[:, V, 5], a[:, rev] * action[:, G, 5], a * h[:, rev], a[:, rev] * h]
        )

    kill = valid & (kind == 1)
    keys = (100 * r[kill].astype(np.int64) + dst[kill]) * 10**7 + t[kill]
    rank = np.argsort(keys)
    keys = np.r_[keys[rank], 10**18]
    actors = np.r_[src[kill][rank], 0]
    clock = (100 * rid[:, None] + np.arange(10)) * 10**7 + read[:, None]
    u = np.searchsorted(keys, clock, "right")
    lag = keys[u] - clock
    lag = np.where(live & (lag <= 192) & (lag <= z["remaining"][ix, None] - 32 - DELAY), lag, 193)
    order = np.argsort(lag, axis=1, kind="stable")
    times = lag[idx, order]
    guns = actors[u][idx, order]
    label = order * 5 + guns % 5
    first = times[:, 0] < 193
    two = times[:, 1] < 193
    ties = (first & (times[:, 0] == times[:, 1])) | (two & (times[:, 1] == times[:, 2]))
    keep = c[k + "live"] & ~ties
    y = (np.arange(50) == label[:, 0, None]) & first[:, None]
    follow = (np.arange(50) == label[:, 1, None]) & two[:, None]
    assert not y[~mask].any()
    assert not follow[keep & two][~(mask[keep & two] & ALLOW[label[keep & two, 0]])].any()
    print(keep.sum(), (first & keep).sum(), (two & keep).sum(), (ties & c[k + "live"]).sum())
    out = dict(
        state=state,
        action=both(action),
        wrong=both(action[idx, perm]),
        geometry=geometry * decay,
        react=both(react),
        edge=edge(early, late),
        fake=edge(early, late)[idx, wrong],
        mask=mask,
        keep=keep,
        y=y,
        follow=follow,
        times=times[:, :2],
        labels=label[:, :2],
    )
    np.savez(store("pair"), **out)


if __name__ == "__main__":
    main()
