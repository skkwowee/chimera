"""Per-player shift after opening damage. Separate pre-hit momentum and
movement in the first 250ms. No measured sound or perception."""

import numpy as np
from crocoitefocusshift16 import (
    ROOT,
    approach,
    at,
    degrees,
    development,
    events,
    fit,
    g,
    opening,
    prepare,
    refresh,
    roll,
    sample,
    tensor,
    torch,
)

FILE = ROOT / "crocoitefocusreact-person-local.npz"


def inputs(d, z, b, make):
    q, _ = opening(z)
    row = np.arange(len(q))
    poses = [at(z, h)[q] for h in (-32, -16, -1, 16)]
    a = poses[-1]

    def distance(x):
        p = approach(d, dict(x=x[:, None].repeat(2, axis=1), r=b["r"], live=np.ones(x.shape[:2], bool)))
        return -850 * np.log(p[:, :, :, 0].clip(1e-12))

    ds = list(map(distance, poses))
    focus = ds[-1][row, b["j"]].argmin(1)
    sign = np.where(np.arange(10) >= 5, -1, 1)
    gap = [sign * (v[row, :, focus] - v[row, :, 1 - focus]) for v in ds]
    other = (np.arange(10) != b["i"][:, None]) & (np.arange(10) != b["j"][:, None])
    peer = roll(other)
    ct = np.arange(10) >= 5
    opposed = ct[:, None] != ct
    count = events(z)
    delta = degrees(poses[-2]) - degrees(a)
    reach = np.exp(-np.linalg.norm(a[:, :, None, :3] - a[:, None, :, :3], axis=3) / 1200)
    clear = refresh(z)[q, 1, :, :, 0] & opposed

    def motion(j):
        p = poses[j + 1] - poses[j]
        return np.stack(
            [gap[j + 1] - gap[j], np.linalg.norm(p[:, :, :3], axis=2), np.abs((p[:, :, 3] + 180) % 360 - 180)], 2
        )

    old, pre, post = map(motion, (0, 1, 2))

    def build(mode):
        u = make(mode)[0]
        np.testing.assert_allclose(u[:, :, 0], gap[-1], atol=1e-6)
        cur = post.copy()
        if mode == "lag":
            cur = old.copy()
        if mode == "wrong":
            cur = cur[row[:, None], peer]
        if mode == "still":
            cur = cur * 0
        cues = []
        for k in ("shot", "step", "take"):
            lag = -32 if mode == "old" else 0
            src = count(k, lag - 16, lag + 16)[q] > 0
            if mode == "source":
                src = src[row[:, None], roll(np.ones_like(other))]
            weight = reach * src[:, None, :] * opposed
            cues.extend([(weight * delta.clip(0, 45)).max(2), (weight * clear).max(2)])
        change = np.stack(cues, 2)
        if mode in ("mute", "blind", "still"):
            change *= 0
        if mode == "listener":
            change = change[row[:, None], peer]
        state = np.stack([np.broadcast_to(ct, other.shape), a[:, :, 5], a[:, :, 7], a[:, :, 9]], 2)
        if mode == "simple":
            return np.concatenate([u[:, :, :5], state, pre, old, post], 2)
        return np.concatenate([u[:, :, :5], state, pre, old, cur, u[:, :, 9:], change], 2)

    return build


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, allowed, target, _, make = prepare(d, z)
    build = inputs(d, z, b, make)
    r, i = np.where(allowed)
    y = tensor(target[r, i].astype(np.int64))
    xx = {
        mode: build(mode)[r, i].astype("f")
        for mode in ("full", "still", "wrong", "lag", "simple", "mute", "old", "listener", "source", "blind")
    }
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for mode, x in xx.items():
            if split != "strict" and mode in ("old", "source", "blind"):
                continue
            p = np.mean([fit(x, y, tr[:, r], te[:, r], seed, "direct")[:, 4] for seed in (321, 322, 323)], 0)
            out = np.zeros_like(allowed, dtype=float)
            out[r, i] = p
            b[split + "_" + mode] = out
            print(split, mode, np.mean((target[r, i] - p) ** 2), flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
