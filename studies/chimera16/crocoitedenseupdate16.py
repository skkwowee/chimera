"""At the first live ray strictly before damage, update the probability of
winning the pair exchange. No future shot or exact pre-hit pose is an input."""

import numpy as np
from crocoitedenselabel16 import FILE as LABEL
from crocoitedenseray16 import AUDIT, GRID, development, events, read, sample
from crocoitepreaimphys16 import ROOT, fit, g, miss, scale, torch

FILE = ROOT / "crocoitedenseupdate-reaction-local.npz"
NAMES = [
    "first",
    "beaten",
    "clean",
    "immediate",
    "loss",
    "shot",
    "dead",
    "kill",
    "trade",
    "traded",
    "win",
    "ally",
    "help",
]


def setup(z, d):
    with np.load(LABEL) as f, np.load(AUDIT) as b:
        ix = np.flatnonzero(f["stamp"] < 999)
        h = f["stamp"][ix]
        s, w, v, p, give, take, end, vacant = [b[k][ix] for k in ("s", "w", "v", "p", "give", "take", "end", "vacant")]
    data, _, ids, _ = read()
    q = np.searchsorted(ids, s)
    np.testing.assert_array_equal(ids[q], s)
    t = np.searchsorted(GRID, h)
    assert (h < np.minimum(give, take)).all()
    x = data[q, t]
    prev = data[q, t - 1]
    idx = np.arange(len(s))
    count = events(z)
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]

    def key(k):
        return clock[idx, k]

    def later(name, k):
        return count(name, h, end, key(k)) > 0

    # Rebase death and trade labels at the update, keeping the +128 deadline.
    from crocoiteonairpair16 import OUT

    with np.load(OUT / "popfire-local.npz") as f:
        r, tm, src, dst, gun, kind, _ = f["events"].T
    valid = (kind == 1) & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    keys = (100 * r[valid].astype(np.int64) + dst[valid]) * 10**7 + tm[valid]
    order = np.argsort(keys)
    keys = np.r_[keys[order], 10**18]
    pos = np.searchsorted(keys, clock + h[:, None], "right")
    killer = np.r_[src[valid][order], -1][pos]
    lag = keys[pos] - clock
    killed = lag <= end[:, None]
    back = lag[idx[:, None], killer.clip(0, 9)]
    traded = killed & (back > lag) & (back <= end[:, None])
    trade = (traded & (killer[idx[:, None], killer.clip(0, 9)] == w[:, None])).any(1)
    friends = (np.arange(10) // 5 == w[:, None] // 5) & (np.arange(10) != w[:, None])
    won = give < take
    lost = take < give
    y = np.c_[
        won,
        lost,
        won & (take == 999),
        won & (give <= h + 8),
        lost & (take <= h + 8),
        later("shot", w),
        later("dead", w),
        later("kill", w),
        trade,
        traded[idx, w],
        d.win.to_numpy()[z["r"][s]] == (w < 5),
        killed[idx, p] & (killer[idx, p] != w),
        (friends & killed & (killer == p[:, None])).any(1),
    ].astype("f")
    live = x[:, :, 5] > 0

    def block(a, b):
        u = x[idx, a]
        target = x[idx, b]
        earlier = prev[idx, a]
        delta = scale(u[:, :3] - earlier[:, :3])
        move = scale(target[:, :3] - prev[idx, b, :3]) - delta
        turn = (u[:, 3:5] - earlier[:, 3:5] + 180) % 360 - 180
        same = (np.arange(10) // 5 == a[:, None] // 5) & live
        donors = same & (np.arange(10) != a[:, None])
        dist = np.linalg.norm(x[:, :, :3] - u[:, None, :3], axis=2)
        peer = np.where(donors, dist, np.inf).argmin(1)
        wrong = (x[idx, peer, 3:5] - prev[idx, peer, 3:5] + 180) % 360 - 180
        wrong = np.where(donors.any(1)[:, None], wrong, 0)

        def cues(k):
            return np.column_stack([count(name, h - 12, h, key(k)) for name in ("step", "shot", "give", "take")])

        state = np.c_[
            u[:, 5:8],
            u[:, 8].clip(0, 30),
            u[:, 9:12],
            u[:, 14] > 0,
            np.linalg.norm(delta, axis=1),
            same.sum(1),
            (same * x[:, :, 5]).sum(1),
            (same * x[:, :, 7]).sum(1),
            (donors * np.exp(-dist / 450)).max(1),
        ]
        return (
            state,
            miss(u, target, 0, 0),
            miss(u, target, 0, -turn),
            miss(u, target, 0, -wrong),
            miss(u, target, move, turn),
            miss(u, target, move, -turn),
            cues(a),
            cues(peer) * donors.any(1)[:, None],
        )

    state, aim, old, wrong, forward, reverse, cue, fake = [
        np.c_[a, b] for a, b in zip(block(w, p), block(p, w), strict=True)
    ]
    core = np.c_[h, w == v, w < 5, vacant, np.linalg.norm(x[idx, w, :3] - x[idx, p, :3], axis=1), state]

    def make(mode):
        history = wrong if mode == "peer" else old
        ahead = reverse if mode == "reverse" else forward
        return np.c_[
            core,
            aim * (mode != "previous"),
            history * (mode not in ("current", "bare")),
            ahead * (mode not in ("current", "previous", "bare")),
            (fake if mode == "fake" else cue) * (mode != "bare"),
        ].astype("f")

    return dict(
        ix=ix, s=s, w=w, p=p, v=v, h=h, give=give, take=take, y=y, core=core, aim=aim, old=old, forward=forward, cue=cue
    ), make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = setup(z, d)
    s = a["s"]
    print(len(s), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "current", "previous", "bare", "peer", "reverse", "fake", "direct"):
            if split != "strict" and mode in ("peer", "reverse", "fake", "direct"):
                continue
            x = make(mode)
            y = a["y"] if mode != "direct" else a["y"][:, :1]
            pred = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (211, 212)], 0)
            a[split + "_" + mode] = pred
            print(split, mode, pred.mean(0)[:3], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
