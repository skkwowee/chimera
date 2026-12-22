"""Maghemite. Build a grid of every living opponent of each rival.

One cell per rival of the original killer and opposing potential
target, including the killer and their surviving teammates. Use
Hausmannite clocks and Pyrolusite four-point sight probes for
both directions. Keep projections, visual and acoustic histories
separate for controls. Derive no targets here. Spectator
information only. Development only. Use BRAUNITE_CACHE as scratch.
"""

import time

import numpy as np
from hausmannitebank16 import CACHE, OUT, STEP, cohort, history, locate, read, refresh
from pyrolusitecue16 import degrees, norm, rays

FILE = CACHE / "maghemitebank-opponents-local.npz"


def pair(z):
    x, mid, old = z["x"].transpose(1, 0, 2, 3)
    live = x[:, :, 5] > 0
    row = np.arange(len(x))[:, None]
    rivals = np.arange(5) + 5 * (z["killer"][:, None] < 5)
    foes = np.arange(5) + 5 * (z["killer"][:, None] >= 5)
    possible = live[row, rivals][:, :, None] & live[row, foes][:, None, :]
    a, b, c = np.where(possible)
    i = rivals[a, b]
    j = foes[a, c]
    cur, moves = rays(z, a, i, j)
    dist = norm(x[a, i, :3] - x[a, j, :3])
    k = z["killer"][a]
    to_k = x[a, k, :3] - x[a, i, :3]
    to_j = x[a, j, :3] - x[a, i, :3]
    dot = ((to_k * to_j).sum(1) / (dist * norm(to_k)).clip(1)).clip(-1, 1)

    def pack(v):
        m = np.zeros((*possible.shape, v.shape[1]), "f")
        assert np.isfinite(v).all()
        m[a, b, c] = v.clip(-4, 4)
        return m

    head = [
        np.c_[
            k == j,
            np.exp(-dist / 450),
            np.log1p(dist) / 7,
            dot,
            np.exp(20 * (dot - 1)),
            np.exp(-norm(x[a, k, :3] - x[a, j, :3]) / 400),
        ]
    ]
    recent = degrees(x)
    prior = degrees(old)
    audio = []
    for g, (p, q) in enumerate(((i, j), (j, i))):
        v = x[a, p]
        face = np.exp(-recent[a, p, q] / 12)
        past = np.exp(-prior[a, p, q] / 12)
        ready = (v[:, 8] > 0) & (v[:, 9] == 0) & (v[:, 14] <= 0)
        turn = ((v[:, 3] - old[a, p, 3] + 180) % 360 - 180) / 45
        ray = x[a, q, :3] - x[a, p, :3]
        offset = np.arctan2(ray[:, 1], ray[:, 0]) - np.deg2rad(v[:, 3])
        speed = norm(v[:, :3] - mid[a, p, :3])
        early = norm(mid[a, p, :3] - old[a, p, :3])
        head.append(
            np.c_[
                v[:, 5] / 100,
                v[:, 6] / 100,
                v[:, 7] / 4500,
                v[:, 10],
                v[:, 11],
                v[:, 14] > 0,
                ready,
                speed / 30,
                early / 30,
                (early - speed) / 30,
                speed < 4,
                np.exp(-z["activity"][a, p, 0] / 12),
                np.exp(-z["last_hit"][a, p, q] / 16),
                face,
                past,
                np.exp(-recent[a, p, q] / 48),
                face - past,
                turn * np.sin(offset),
                np.abs(turn),
                z["seen"][a, 0, p, q],
                z["seen"][a, 1, p, q],
                cur[:, g],
                cur[:, g, 2] * ready,
            ]
        )
        for channel, radius in enumerate([1100, 2000]):
            active = (np.arange(10) // 5 == p[:, None] // 5) & (np.arange(10) != p[:, None])
            cues = z["emit"][a, 1, channel] & (norm(old[a, :, :3] - old[a, p, None, :3]) < radius)
            report = cues[np.arange(len(a)), q] & ~(cues & active).any(1)
            audio.extend([report, report * face, report * (face - past)])

    def probe(key):
        v = moves[key]
        return pack(
            np.column_stack(
                [np.c_[v[:, g, :, 0], v[:, g, :, 2], v[:, g, :, 3].max(1), v[:, g, :, 1].mean(1)] for g in range(2)]
            )
        )

    return dict(
        possible=possible,
        base=pack(np.column_stack(head)),
        cue=pack(np.column_stack(audio)),
        **{k: probe(k) for k in ("fresh", "wrong", "stale", "reverse")},
    )


def main():
    start = time.monotonic()
    d, base, _, _ = cohort()
    b = history()
    ix, off = locate(b, base)
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    items = []
    for dt in STEP:
        z = base if dt == 0 else refresh(b, base, ix, off, dt, e)[0]
        items.append(dict(r=z["r"], tick=z["tick"], killer=z["killer"], **pair(z)))
        print(dt, len(z["r"]), items[-1]["possible"].sum(), round(time.monotonic() - start, 2), flush=True)
    m = {k: np.concatenate([a[k] for a in items]) for k in items[0]}
    old = read()
    for k in ["r", "tick", "killer"]:
        np.testing.assert_array_equal(m[k], old[k])
    np.testing.assert_array_equal(m["possible"].any(2), old["live"])
    np.testing.assert_array_equal(m["base"][:, :, :, 0].sum(2), old["live"])
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, **m)
    print(FILE, round(time.monotonic() - start, 2))


if __name__ == "__main__":
    main()
