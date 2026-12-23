"""Replicate shot bearings. Separate opening killer, other live
opponents, emission window and the bearing of a non-shooting rival."""

import numpy as np
from crocoiteazuriteduel16 import degrees
from crocoiteeuclasechoice16 import ROOT, data, development, events, fit, g, rotate, sample, torch

FILE = ROOT / "crocoiteeuclaseshot-local.npz"


def audio(z, a):
    s = a["s"]
    q, u = a["q"], a["u"]
    i = s[q]
    count = events(z)
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    now = z["x"][s, 8]
    live = now[:, :, 5] > 0
    enemy = live[q] & (u[:, None] // 5 != np.arange(10) // 5)
    other = rotate(live)[q]
    opener = np.arange(10) == z["p"][i, None]
    eye = now[q, u, 3, None]
    seen = np.zeros_like(enemy)
    for j in range(1, 9):
        x = z["x"][s, j]
        seen |= z["view"][i, j - 1, u] & (degrees(x)[q, u] <= 45) & (x[q, u, 14, None] <= 0)

    def bearing(j):
        x = z["x"][s, j]
        delta = x[q, :, :3] - x[q, u, None, :3]
        gap = np.linalg.norm(delta, axis=2)
        angle = np.arctan2(delta[:, :, 1], delta[:, :, 0]) - np.deg2rad(eye)
        return gap, np.sin(angle)

    dist, side = bearing(8)
    mask = np.zeros_like(enemy)
    for t in (0, 16, 32):
        mask |= (count("shot", t - 16, t, clock)[q] > 0) & enemy
    a["hidden"] = (mask & ~seen).any(1)
    a["other"] = (mask & ~opener).any(1)
    a["covered"] = seen.any(1)

    def make(base, mode):
        out = base.copy()
        for k, t in enumerate((0, 16, 32)):
            end = t - 16 if mode == "stale" else t
            emit = (count("shot", end - 16, end, clock)[q] > 0) & enemy
            if mode == "exclude":
                emit &= ~opener
            if mode == "opener":
                emit &= opener
            if mode == "hidden":
                emit &= ~seen
            if mode == "seen":
                emit &= seen
            if mode == "mute":
                emit[:] = False
            gap, direction = bearing(4 + 2 * k) if mode == "past" else (dist, side)
            strength = emit * np.exp(-gap / 1300)
            if mode == "wrong":
                direction = np.take_along_axis(direction, other, 1)
            if mode == "unsigned":
                direction = side * 0
            signed = (strength * direction).sum(1)
            out[:, 0, -5 + 2 * k] = signed
            out[:, 1, -5 + 2 * k] = -signed
            # Six movement, four geometry and six sound direction columns.
            out[:, :, -16 - 9 + 4 * k] = strength.max(1)[:, None]
        return out

    return make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = data(z)
    src = audio(z, a)
    base = make("mute")
    np.testing.assert_allclose(src(base, "shot"), make("shot"), atol=1e-5)
    s = np.repeat(a["s"][a["q"]], 2)
    y = a["y"]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("shot", "mute", "unsigned", "wrong", "stale", "opener", "exclude", "hidden", "seen", "past"):
            x = src(base, mode).reshape(len(s), -1)
            a[split + "_" + mode] = fit(x, y.reshape(len(s), -1), tr[:, s], te[:, s], 701, True).sum(0).reshape(y.shape)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
