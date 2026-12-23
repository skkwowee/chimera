"""Reversal of a player moving away from the victim before the opening hit."""

import numpy as np
from crocoitefocusshift16 import (
    ROOT,
    at,
    degrees,
    development,
    events,
    fit,
    g,
    opening,
    refresh,
    roll,
    sample,
    tensor,
    torch,
)

FILE = ROOT / "crocoitepivotnet-run-local.npz"


def dot(a, b):
    return (a * b).sum(2)


def norm(a):
    return np.linalg.norm(a, axis=2)


def data(z):
    q, _ = opening(z)
    b = {k: z[k][q] for k in ("r", "t", "i", "j")}
    row = np.arange(len(q))
    slot = np.arange(10)
    other = (slot != b["i"][:, None]) & (slot != b["j"][:, None])
    peer = roll(other)

    def pose(h):
        return at(z, h)[q]

    a = pose(16)
    prev = pose(-1)
    point = prev[row, b["j"], :3][:, None, :]
    delta = point - prev[:, :, :3]
    dist = norm(delta)
    u = delta / dist[:, :, None].clip(1)

    def v(l, h):
        return (pose(h)[:, :, :3] - pose(l)[:, :, :3]) * 64 / (h - l)

    p = v(-32, -1)

    def motion(l, h):
        w = v(l, h)
        facing = degrees(pose(h))[row, :, b["j"]]
        return np.stack(
            [
                dot(w, u),
                norm(w),
                dot(w, p) / (norm(w) * norm(p)).clip(1),
                np.abs(w[:, :, 2]),
                facing,
                degrees(pose(l))[row, :, b["j"]] - facing,
            ],
            2,
        )

    before = motion(-32, -1)
    now = motion(-1, 16)
    prior = motion(-16, -1)
    early = motion(0, 8)
    late = motion(8, 16)
    allowed = other & (norm(p) > 40) & (dot(p, u) < -20)

    def hit(h):
        w = v(16, h)
        valid = (z["remaining"][q] >= h) & (b["t"] + h < z["plant"][q])
        return (dot(p, w) < 0) & (dot(w, u) > 40) & (pose(h)[:, :, 5] > 0) & valid[:, None]

    ct = slot >= 5
    opp = ct[:, None] != ct
    clear = refresh(z)[q, 1, :, :, 0] & opp
    line = clear * (a[:, :, 14, None] <= 0) * np.exp(-degrees(a) / 10)
    d = np.linalg.norm(a[:, :, None, :3] - a[:, None, :, :3], axis=3)
    count = events(z)
    ally = b["j"][:, None] // 5 == slot // 5
    state = np.stack(
        [np.broadcast_to(ct, dist.shape), ally, dist, np.log1p(dist), prev[:, :, 5], prev[:, :, 7], prev[:, :, 9]], 2
    )
    sight = np.stack([clear.any(2), line.max(1), line.max(2), a[:, :, 14] > 0], 2)

    def build(mode):
        cur = {"stale": prior, "wrong": now[row[:, None], peer], "early": early, "late": late, "still": now * 0}.get(
            mode, now
        )
        core = np.concatenate([state, before, prior, cur], 2)
        if mode == "simple":
            return core
        cues = []
        for k in ("shot", "step", "take"):
            end = -16 if mode == "old" else 0
            src = count(k, end - 16, end)[q] > 0
            if mode == "source":
                src = src[row[:, None], roll(np.ones_like(other))]
            prox = src[:, None, :] * np.exp(-d / (800 if k == "step" else 1600))
            cues.extend(
                [(prox * opp).max(2), (prox * opp * ~clear).max(2), (prox * ~opp * (slot[:, None] != slot)).max(2)]
            )
        signal = np.stack(cues, 2)
        direct = sight.copy()
        if mode == "mute":
            signal *= 0
        if mode == "blind":
            direct *= 0
        if mode == "listener":
            signal = signal[row[:, None], peer]
        return np.concatenate([core, direct, signal], 2)

    return b, allowed, hit, build


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, allowed, hit, make = data(z)
    r, i = np.where(allowed)
    target = hit(128)
    y = tensor(target[r, i].astype(np.int64))
    print(len(r), (i >= 5).sum(), target[r, i][i >= 5].sum(), flush=True)
    modes = ("full", "simple", "wrong", "stale", "still", "blind", "mute", "listener", "source", "old", "early", "late")
    xx = {k: make(k)[r, i].astype("f") for k in modes}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for mode, x in xx.items():
            if split != "strict" and mode not in ("full", "simple", "wrong", "stale", "mute", "listener"):
                continue
            p = np.mean([fit(x, y, tr[:, r], te[:, r], seed, "direct")[:, 4] for seed in (321, 322, 323)], 0)
            b[split + "_" + mode] = p
            print(split, mode, np.mean((target[r, i] - p) ** 2), flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
