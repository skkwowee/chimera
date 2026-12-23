"""Shared live-slot forecasts at +32 before selecting later contact.
Include attack and incoming pressure from every live player."""

import numpy as np
from crocoitefrontray16 import FILE as RAY
from crocoitefrontray16 import at, development, sample
from crocoiteonairpair16 import OUT, degrees, events
from crocoitepreaimphys16 import ROOT, fit, g, torch

FILE = ROOT / "crocoitefrontten-risk-local.npz"
NAMES = ["dead", "quick", "kill", "give", "take", "shot", "trade", "traded", "involved", "fastshot"]


def build(z):
    with np.load(RAY) as f:
        s, j, moves, has = [f[k] for k in ("s", "j", "moves", "has")]
    i = z["i"][s]
    x = at(z, 32)[s]
    prev = at(z, 24)[s]
    live = x[:, :, 5] > 0
    q, w = np.where(live)
    slot = np.arange(10)
    side = slot[:, None] // 5 == slot // 5
    allies = side & ~np.eye(10, dtype=bool)
    clock = (100 * z["r"][s, None].astype(np.int64) + slot) * 10**7 + z["t"][s, None]
    end = np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1))
    count = events(z)

    def outcome(k, stop=128):
        return count(k, 32, np.minimum(end, stop)[:, None], clock) > 0

    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, _ = f["events"].T
    valid = (kind == 1) & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    keys = (100 * r[valid].astype(np.int64) + dst[valid]) * 10**7 + t[valid]
    order = np.argsort(keys)
    keys = np.r_[keys[order], 10**18]
    pos = np.searchsorted(keys, clock + 32, "right")
    killer = np.r_[src[valid][order], -1][pos]
    lag = keys[pos] - clock
    back = lag[np.arange(len(s))[:, None], killer.clip(0, 9)]
    traded = (lag < back) & (back <= end[:, None])
    trade = np.zeros_like(live)
    r0, v0 = np.where(traded)
    trade[r0, killer[r0, killer[r0, v0]]] = True
    view = z["view"][s, 7]
    angle = degrees(x)
    facing = np.exp(-angle / 10) * (x[:, :, 14, None] <= 0)
    aim = facing * view
    prior = z["view"][s, 6]
    old = degrees(prev)
    gap = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    close = np.exp(-gap / 600) * live[:, None, :]

    def maxes(a):
        return np.c_[a.max(2)[q, w], a.max(1)[q, w]]

    def totals(a):
        return np.c_[a.sum(2)[q, w], a.sum(1)[q, w]]

    def nearby(mask):
        return (close * mask).max(2)[q, w]

    def cues(items):
        return np.column_stack([count(k, h - 16, h, clock)[q, w] for k in items for h in (16, 32)])

    def stats(mask):
        return np.c_[mask.sum(2)[q, w], (mask * x[:, None, :, 5]).sum(2)[q, w], (mask * x[:, None, :, 7]).sum(2)[q, w]]

    state = np.c_[
        w < 5,
        w == i[q],
        w == j[q],
        x[q, w, 5:8],
        x[q, w, 8].clip(0, 30),
        x[q, w, 9:12],
        x[q, w, 14] > 0,
        np.linalg.norm(x[q, w, :3] - prev[q, w, :3], axis=1),
        stats(live[:, None, :] & side),
        stats(live[:, None, :] & ~side),
        nearby(allies),
        nearby(~side),
        cues(["give", "take"]),
    ]
    contact = np.c_[
        maxes(aim),
        totals(view),
        maxes(view * close),
        maxes(view * np.exp(-old / 10)),
        totals(prior),
        totals(z["veil"][s, 7]),
    ]
    audio = cues(["step", "shot"])
    cover = np.einsum("ij,bjk->bik", allies.astype("f"), aim)
    support = np.c_[maxes(cover * view), maxes(cover * aim), totals(aim)]

    def project(m):
        feats = []
        for k in range(3):
            ray = moves[:, :, :, m, k]
            predicted = ray * facing
            feats.extend([maxes(predicted), maxes(ray * close), totals(ray)])
        return np.column_stack(feats)

    paths = [project(m) for m in range(4)]
    dead = outcome("dead")
    give = outcome("give")
    take = outcome("take")
    # No use of future input arrays. The final target is a change in
    # shot activity within the next quarter second.
    labels = np.column_stack(
        [
            k[q, w]
            for k in (
                dead,
                outcome("dead", 64),
                outcome("kill"),
                give,
                take,
                outcome("shot"),
                trade,
                traded,
                give | take,
                outcome("shot", 48),
            )
        ]
    ).astype("f")

    def make(mode):
        m = {"reverse": 1, "source": 2, "target": 3}.get(mode, 0)
        return np.c_[
            state, contact, support * (mode != "alone"), audio * (mode != "mute"), paths[m] * (mode != "none")
        ].astype("f")

    return dict(s=s, i=i, j=j, q=q, w=w, y=labels, live=live, view=view, has=has[q, w]), make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    s = a["s"][a["q"]]
    print(len(s), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "none", "reverse", "source", "target", "alone", "mute", "direct"):
            if split != "strict" and mode in ("source", "target", "alone", "mute"):
                continue
            x = make(mode)
            y = a["y"] if mode != "direct" else a["y"][:, :1]
            pred = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (605, 606)], 0)
            a[split + "_" + mode] = pred
            print(split, mode, pred.mean(0)[:2], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
