"""Observe a loss of CT proximity and a subsequent T approach.
A site is defined by radar and navigation, not the eventual objective."""

import numpy as np
from crocoitefocusshift16 import (
    ROOT,
    approach,
    at,
    degrees,
    development,
    fit,
    g,
    inventory,
    opening,
    refresh,
    roll,
    sample,
    tensor,
    torch,
)
from crocoitepulsevalue16 import updated

FILE = ROOT / "crocoitepivotgap-space-local.npz"


def prepare(d, z):
    q, ix = opening(z)
    b = {k: z[k][q] for k in ("r", "t", "i", "j")}
    row = np.arange(len(q))
    times = (-16, 16, 128, 160, 192, 256, 320)
    poses = np.stack([at(z, h)[q] for h in times])
    x = np.concatenate(poses)
    p = approach(
        d, dict(x=x[:, None].repeat(2, axis=1), r=np.tile(b["r"], len(times)), live=np.ones(x.shape[:2], bool))
    )
    dists = -850 * np.log(p[:, :, :, 0].clip(1e-12)).reshape(len(times), len(q), 10, 2)
    far = dists[1, row, b["j"]].argmax(1)
    dist = np.take_along_axis(dists, far[None, :, None, None], 3)[..., 0]
    near = np.where(poses[:, :, :, 5] > 0, dist, np.inf)
    ts = near[:, :, :5].min(2)
    ct = near[:, :, 5:].min(2)
    pick = 5 + near[1, :, 5:].argmin(1)
    risk = (ct[1] <= 1200) & (ts[1] > 800)
    # Eligibility depends only on the +16 state.
    valid = (np.array(times)[:, None] <= z["remaining"][q]) & (np.array(times)[:, None] + b["t"] < z["plant"][q])
    moved = np.linalg.norm(poses[2, row, pick, :3] - poses[1, row, pick, :3], axis=1) > 100
    gap = (ct[2] > ct[1] + 150) & moved & (poses[2, row, pick, 5] > 0) & valid[2]
    sustained = gap & (ct[3] > ct[1] + 150) & valid[3]
    advance = (valid[3:] & (ts[3:] <= ts[2] - 250) & np.isfinite(ts[2])).any(0)
    entry = (valid[3:] & (ts[3:] <= 800)).any(0) & (ts[2] > 800)
    code = gap.astype(int) + 2 * advance
    a = poses[1]
    motion = dist[0] - dist[1]
    current = dist[1]
    clear = refresh(z)[q, 1, :, :, 0] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    aim = clear * np.exp(-degrees(a) / 10) * (a[:, :, 14, None] <= 0)
    peers = roll(np.ones_like(current, bool))
    carrier = inventory(z)[ix, :, 0] > 0
    base = updated(d, z)[q]

    def make(mode):
        step = motion.copy()
        if mode == "wrong":
            step = step[row[:, None], peers]
        if mode == "still":
            step *= 0
        out = []
        for part in (slice(0, 5), slice(5, 10)):
            v = current[:, part]
            u = step[:, part]
            idx = np.arange(10)[part][v.argmin(1)]
            out.extend(
                [
                    v.min(1),
                    np.sort(v)[:, 1],
                    v.mean(1),
                    u.max(1),
                    step[row, idx],
                    a[row, idx, 5],
                    idx == b["i"],
                    idx == b["j"],
                ]
            )
            if mode != "blind":
                out.extend([aim.max(1)[row, idx], aim.max(2)[row, idx], clear[row, idx].sum(1)])
        out.append((current * carrier).sum(1))
        return (base if mode == "base" else np.column_stack(out) if mode == "local" else np.column_stack([base, *out]))[
            risk
        ]

    return {k: v[risk] for k, v in b.items()}, risk, code[risk], sustained[risk], entry[risk], make


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, _, code, sustained, entry, make = prepare(d, z)
    print(len(code), np.bincount(code), sustained.sum(), entry.sum(), flush=True)
    y = tensor((2 * code + d.win.to_numpy()[b["r"]]).astype(np.int64))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for mode in ("full", "local", "still", "wrong", "blind", "base", "direct"):
            x = make(mode).astype("f")
            p = np.mean([fit(x, y, tr, te, s, mode) for s in (261, 262, 263)], 0)
            b[split + "_" + mode] = p[:, 4:] if mode == "direct" else p[:, :4]
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
