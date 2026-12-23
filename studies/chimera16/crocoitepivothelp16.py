"""Counterfire from a nearby ally without an estimated open line to
the shooter. Separate hits before victim death from later responses."""

import numpy as np
from crocoitemapscore16 import m
from crocoitepivotnet16 import (
    ROOT,
    at,
    degrees,
    development,
    dot,
    events,
    fit,
    g,
    norm,
    opening,
    refresh,
    roll,
    sample,
    tensor,
    torch,
)
from crocoiterolealert16 import k

FILE = ROOT / "crocoitepivothelp-cover-local.npz"


def responses(z, b, r, u):
    q, _ = opening(z)
    i = b["i"][r]
    j = b["j"][r]
    base = 100 * b["r"][r].astype(np.int64)
    log = k.events()
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, t, src, dst, gun, kind, _ = f["events"].T
        kill = (kind == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1)
        log["finish"] = np.sort((100 * rr[kill].astype(np.int64) + 10 * src[kill] + dst[kill]) * 10**7 + t[kill])

    def next_event(name, slot):
        start = (base + slot) * 10**7 + b["t"][r]
        times = log[name]
        delay = np.append(times, 10**17)[np.searchsorted(times, start + 17)] - start
        return np.where(delay <= 256, delay, np.inf)

    horizon = np.minimum(z["remaining"][q][r], z["plant"][q][r] - b["t"][r] - 1)
    hit = next_event("pair", 10 * u + i)
    hit = np.where(hit <= horizon, hit, np.inf)
    death = next_event("dead", j)
    take = next_event("take", u)
    clean = hit < take
    protect = clean & (hit < death)
    loss = next_event("finish", 10 * i + j)
    reply = next_event("finish", 10 * u + i)
    trade = (loss < reply) & (reply <= horizon) & np.isfinite(reply)
    return hit, clean, protect, trade, death


def prepare(z):
    q, _ = opening(z)
    b = {key: z[key][q] for key in ("r", "t", "i", "j")}
    row = np.arange(len(q))
    slot = np.arange(10)
    i = b["i"]
    j = b["j"]
    ally = (slot // 5 == j[:, None] // 5) & (slot != j[:, None])
    other = roll(ally)
    a = at(z, 16)[q]
    old = at(z, -1)[q]
    clear = refresh(z)[q, 1]
    line = clear[row, :, i, 0]

    def dist(x, y):
        return norm(x[:, :, :3] - x[row, y, None, :3])

    gap = dist(a, j)
    mask = ally & (gap <= 1000) & ~line
    r, u = np.where(mask)
    count = events(z)
    base = np.stack(
        [
            gap,
            dist(a, i),
            a[:, :, 5],
            a[:, :, 7],
            a[:, :, 9],
            a[:, :, 14] > 0,
            np.broadcast_to(j[:, None] < 5, line.shape),
        ],
        2,
    )

    def angle(x):
        ang = degrees(x)
        return np.stack([ang[row, :, i], ang[row, :, j], ang[row, i, :], np.exp(-ang[row, :, i] / 15)], 2)

    prev = angle(old)
    now = angle(a)

    def movement(x, y):
        step = y[:, :, :3] - x[:, :, :3]
        values = [norm(step)]
        for dest in (i, j):
            delta = x[row, dest, None, :3] - x[:, :, :3]
            values.append(dot(step, delta) / norm(delta).clip(1))
        return np.stack(values, 2)

    before = movement(at(z, -16)[q], old)
    current = movement(old, a)
    pressure = np.stack(
        [clear[row, :, i, 1], clear[row, i, :, 0], (clear[:, :, :, 0] & (slot[:, None] // 5 != slot // 5)).sum(2)], 2
    )
    duel = np.c_[a[row, i, 5], a[row, j, 5], z["dmg"][q], clear[row, j, i, 0], now[row, i, 1], now[row, j, 0]]
    space = np.linalg.norm(a[:, :, None, :3] - a[:, None, :, :3], axis=3)

    def make(mode):
        idx = other if mode == "wrong" else np.broadcast_to(slot, line.shape)
        h = -16 if mode == "old" else 0
        cues = []
        for key in ("shot", "step", "take"):
            src = count(key, h - 16, h)[q] > 0
            if mode == "source":
                src = src[row[:, None], roll(np.ones_like(ally))]
            prox = src[:, None] * np.exp(-space / (750 if key == "step" else 1600))
            cues.extend(
                [
                    (prox * (slot[:, None] // 5 != slot // 5)).max(2),
                    (prox * (slot[:, None] // 5 == slot // 5) * (slot[:, None] != slot)).max(2),
                ]
            )
        cue = np.stack(cues, 2)
        if mode == "mute":
            cue *= 0
        if mode == "listener":
            cue = cue[row[:, None], other]
        v = prev if mode == "stale" else now
        action = np.concatenate([v, prev - v, current if mode != "still" else current * 0], 2)
        if mode == "distance":
            return np.c_[base[r, u], duel[r]]
        if mode == "simple":
            return np.c_[base[r, u], duel[r], before[r, u], action[r, u]]
        return np.c_[base[r, u], duel[r], before[r, u], action[r, idx[r, u]], pressure[r, u], cue[r, u]]

    return b, r, u, make


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, r, u, make = prepare(z)
    hit, clean, protect, trade, death = responses(z, b, r, u)
    code = np.where(protect, 0, np.where(clean, 1, np.where(np.isfinite(hit), 2, 3)))
    print(len(r), len(np.unique(r)), np.bincount(code), trade.sum(), flush=True)
    y = tensor((2 * code + np.isfinite(hit)).astype(np.int64))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for mode in (
            "full",
            "simple",
            "wrong",
            "distance",
            "mute",
            "listener",
            "source",
            "old",
            "stale",
            "still",
            "direct",
        ):
            if split != "strict" and mode in ("old", "source", "still"):
                continue
            x = make(mode).astype("f")
            p = np.mean([fit(x, y, tr[:, r], te[:, r], seed, mode) for seed in (321, 322, 323)], 0)
            b[split + "_" + mode] = p[:, 4:] if mode == "direct" else p[:, :4]
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
