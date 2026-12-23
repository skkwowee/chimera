"""Isolate opponent steps at fixed motion, direction and sight."""

import numpy as np
from crocoiteflashten16 import ROOT, board, degrees, development, fit, g, m, prepare, sample, torch

FILE = ROOT / "crocoitestridenet-motion-local.npz"


def motion(z, a, arm):
    s, h, x, live, rays = board(z)
    q, u = a["q"], a["u"]
    np.testing.assert_array_equal(a["s"], s)
    now = x[:, :, :3]
    old = z["x"][s, np.searchsorted(z["off"], h - 8), :, :3]
    speed = np.linalg.norm(now - old, axis=2).clip(0, 40)

    def distance(v):
        return np.linalg.norm(v[:, :, None, :] - v[:, None, :, :], axis=3)

    dist = distance(now)
    closing = (distance(old) - dist).clip(-60, 60)
    enemy = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    line = rays[:, :, :, 0] & enemy
    aim = line * np.exp(-degrees(x) / 12) * (x[:, :, 14, None] <= 0)
    inbound = aim.transpose(0, 2, 1)
    weight = np.exp(-dist / 800) * enemy

    def block(emit):
        strength = weight * emit[:, None, :]
        return np.column_stack(
            [
                v[q, u]
                for v in (
                    strength.sum(2),
                    (strength * ~line).sum(2),
                    (aim * emit[:, None, :]).max(2),
                    (inbound * emit[:, None, :]).max(2),
                )
            ]
        )

    def pool(v):
        val = weight * live[:, None, :] * v
        return np.c_[val.max(2)[q, u], val.sum(2)[q, u], (val * ~line).max(2)[q, u]]

    feats = np.c_[
        pool(speed[:, None, :]),
        pool(closing.clip(0)),
        pool((-closing).clip(0)),
        pool((speed > 18)[:, None, :]),
        pool((speed > 26)[:, None, :]),
    ]
    base = arm("full")
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, t, src, _, _, kind, _ = f["events"].T
    ok = (kind == 3) & (src >= 0)
    times = np.sort((100 * rr[ok].astype(np.int64) + src[ok]) * 10**7 + t[ok])
    key = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None] + h[:, None]

    def step(lag):
        return np.searchsorted(times, key - lag, "right") > np.searchsorted(times, key - lag - 8, "right")

    np.testing.assert_allclose(base[:, -11:-7], block(step(0)), atol=1e-6)
    emit = step(0) & live
    _, first, idx, n = np.unique(q * 2 + u // 5, return_index=True, return_inverse=True, return_counts=True)
    peer = first[idx] + (np.arange(len(q)) - first[idx] + 1) % n[idx]
    shifted = np.zeros_like(emit)
    shifted[q, u] = emit[q, u[peer]]
    np.testing.assert_array_equal(shifted.reshape(-1, 5).sum(1), emit.reshape(-1, 5).sum(1))
    base[:, -11:-7] = block(emit)
    alt = dict(wrong=block(shifted), stale=block(step(16) & live), fast=block((speed > 18) & live))

    def make(mode):
        v = base.copy()
        if mode in ("none", "bare"):
            v[:, -11:-7] = 0
        if mode in alt:
            v[:, -11:-7] = alt[mode]
        return np.c_[v, feats * (mode not in ("bare", "step"))].astype("f")

    seen = line.any(2)
    for tick in (24, 32, 40, 48, 56, 64):
        ix = np.flatnonzero(h == tick)
        prev = ix - 1
        assert (s[ix] == s[prev]).all()
        seen[ix] |= seen[prev]
    return make, dict(quiet=base[:, -21:-19].sum(1) == 0, hidden=~seen[q, u], emission=base[:, -11] > 0)


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    a, arm = prepare(z)
    make, flags = motion(z, a, arm)
    a.update(flags)
    s = a["s"][a["q"]]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "none", "wrong", "stale", "fast", "step", "bare"):
            if split != "strict" and mode in ("step", "bare", "fast"):
                continue
            x = make(mode)
            p = np.mean([fit(x, a["y"], tr[:, s], te[:, s], seed).sum(0) for seed in (551, 552)], 0)
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
