"""Estimate pairwise readiness with horizontal speed, braking, aim and earlier fire."""

import numpy as np
from crocoiteeuclasenovadata16 import OUT, degrees, events, load, rotate

FILE = OUT / "crocoiteeuclasenovaready-local.npz"


def main():
    b, z, _, _ = load()
    s = b["s"]
    x = z["x"][s, 4]
    live = b["mask"]
    n = np.arange(len(s))[:, None, None]
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    assert (z["off"][:5] == [-32, -16, -8, -1, 0]).all()
    old = z["x"][s, 1, :, :2]
    mid = z["x"][s, 2, :, :2]
    mid = np.where((z["x"][s, 2, :, 5:6] > 0), mid, 0.5 * (old + x[:, :, :2]))

    def speed(v):
        return np.linalg.norm(v, axis=2).clip(max=320)

    fast = speed((x[:, :, :2] - z["x"][s, 3, :, :2]) * 64)
    previous = speed((mid - old) * 8)
    view = z["view"][s, 3][n, j, i]
    aligned = np.exp(-degrees(x)[n, j, i] / 12) * view * (x[n, j, 14] <= 0)
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    perm = rotate(b["alive"])

    def build(speed, prior, end=-1, swap=False):
        stable = np.exp(-((speed / 90) ** 2))
        brake = (prior - speed).clip(0, 240) / 240
        recent = count("shot", end - 4, end) > 0
        burst = (count("shot", end - 24, end) / 4).clip(max=1)
        step = count("step", end - 16, end) > 0

        def pick(v):
            if swap:
                v = v[np.arange(len(s))[:, None], perm]
            return v[n, j], np.broadcast_to(v[:, :, None], live.shape)

        a, c = pick(stable)
        f, g = pick(brake)
        r, h = pick(recent)
        u, v = pick(burst)
        m, o = pick(step)
        return np.stack([a, c, f, g, aligned * a, aligned * (1 - c), r, h, u, v, m, o], axis=-1) * live[..., None]

    full = build(fast, previous)
    out = dict(
        steady=full.copy(),
        burst=full,
        swapped=build(fast, previous, swap=True),
        slow=build(previous, previous, -33),
        fire=full.copy(),
    )
    out["steady"][..., 6:] = 0
    out["fire"][..., :6] = 0
    print(np.quantile(fast[b["alive"]], [0.25, 0.5, 0.95]))
    np.savez(FILE, **{k: v.astype("f") for k, v in out.items()})


if __name__ == "__main__":
    main()
