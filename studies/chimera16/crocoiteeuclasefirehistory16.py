"""History through the forecast tick. Encode shots, directed hits, recent
teammate fire, angular closure and approach in both directions."""

import numpy as np
from crocoiteeuclaseexitgrid16 import OUT, events
from crocoiteeuclasefirenet16 import GRID, ROOT, sample
from crocoiteeuclaseray16 import degrees, grid

FILE = ROOT / "crocoiteeuclasefirehistory-local.npz"


def main():
    z = sample()
    s, q, j, path = grid(z)
    count = events(z)
    with np.load(GRID) as a, np.load(OUT / "popfire-local.npz") as f:
        t, u, v = a["t"], a["u"], a["v"]
        live = a["live"]
        x = a["x"]
        for k, val in [("q", q[t]), ("s", s), ("j", j[t])]:
            np.testing.assert_array_equal(a[k], val)
        rnd, tick, src, dst, gun, kind, hp = f["events"].T
    r = z["r"][s[q]].astype(np.int64)
    stamp = z["t"][s[q]] + 32 * (j + 1)
    clock = (100 * r[:, None] + np.arange(10)) * 10**7 + stamp[:, None]
    shot = (gun == 1) & (kind == 2) & (src >= 0)
    shotkeys = np.sort((100 * rnd[shot].astype(np.int64) + src[shot]) * 10**7 + tick[shot])

    def age(at):
        prev = np.r_[-(10**16), shotkeys][np.searchsorted(shotkeys, at, "right")]
        return (at - prev).clip(0, 256)

    now = path[:, -1]
    old = path[:, -3]
    theta = degrees(now)
    before = degrees(old)
    ready = now[:, :, 5] > 0
    shotage = age(clock)
    freq = count("shot", -32, 0, clock)
    step = count("step", -32, 0, clock)
    close = np.linalg.norm(now[:, :, None, :3] - now[:, None, :, :3], axis=3)
    earlier = np.linalg.norm(old[:, :, None, :3] - old[:, None, :, :3], axis=3)
    team = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    mate = team & ~np.eye(10, dtype=bool)
    other = mate[None] & ready[:, None, :]
    active = other & (close < 800) & (freq[:, None, :] > 0)
    nearby = active.sum(2)
    support = (active[:, :, :, None] & (theta[:, None, :, :] < 20)).any(2)
    ix, h = np.where(live)
    rows = t[ix]
    out = {}
    for name, i, k, off in (("own", u[ix], v[ix, h], 0), ("rival", v[ix, h], u[ix], 41)):
        key = (100 * r[rows] + 10 * i + k) * 10**7 + stamp[rows]
        cols = []
        for dt in (0, -16, -32):
            pair = count("pair", dt - 16, dt, key) > 0
            give = count("give", dt - 16, dt, clock)[rows, i] > 0
            fires = count("shot", dt - 16, dt, clock)[rows, i]
            assert np.all(~pair | give)
            np.testing.assert_array_equal(fires > 0, x[ix, h, off + 8 - dt // 16])
            cols.extend([pair, give, fires.clip(max=4) / 4])
        gap = shotage[rows, i]
        angle = (before[rows, i, k] - theta[rows, i, k]).clip(-45, 45) / 45
        shift = (earlier[rows, i, k] - close[rows, i, k]).clip(-100, 100) / 100
        cols.extend(
            [
                np.exp(-gap / 6),
                np.exp(-gap / 24),
                nearby[rows, i].clip(0, 2) / 2,
                support[rows, i, k],
                angle,
                shift,
                step[rows, i] > 0,
            ]
        )
        data = np.zeros((*live.shape, len(cols)), "f")
        data[ix, h] = np.column_stack(cols)
        out[name] = data
        print(name, data.sum((0, 1)))
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
