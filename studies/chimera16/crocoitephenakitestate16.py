"""Same 10-player map, economy, aim and sight summaries at every
landmark. Only live preplant reads are eligible."""

import numpy as np
from crocoitebondscore16 import context
from crocoitefeedprice16 import design
from crocoitekyaniteprice16 import FILE as PRICE
from crocoitelapisray16 import FILE as RAY
from crocoitephenakitenet16 import RAW, ROOT, TICKS, development, sample, valid

FILE = ROOT / "crocoitephenakitestate-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(RAW) as b, np.load(RAY) as r, np.load(PRICE) as f:
        s = b["s"]
        for a in (f, r):
            np.testing.assert_array_equal(s, a["s"])
        full = b["x"][:, ::4]
        hp = full[:, :, :, 5].clip(0, 100).astype(float)
        rays = r["line"][:, ::4]
        seen = r["seen"][:, ::4]
        angles = r["gaze"][:, ::4]
        assert np.all(np.diff(hp, axis=1) <= 0)
        ok = valid(z, s)
        y = f["y"]
    n = len(s)
    idx = np.repeat(s, 5)
    stamp = np.tile(np.r_[32, TICKS], n)
    x = full.reshape(-1, 10, 15)
    live = x[:, :, 5] > 0
    state = design(d, z, idx, stamp, x, live, rays.reshape(-1, 10, 10, 1)).reshape(n, 5, -1)
    np.testing.assert_allclose(state[:, 0], context(z, d, 32, s)[0])
    side = np.where(np.arange(10) < 5, 1.0, -1.0)

    def signed(v):
        return v @ side

    def change(v):
        return signed(v[:, 1:] - v[:, :1])

    alive = (hp > 0).astype(float)
    loss = (hp[:, :1] - hp[:, 1:]) / 100
    diff = change(hp) / 100
    count = change(alive)
    actor = np.arange(10) == z["p"][s, None]
    dead = change(alive * actor[:, None])
    opener = change(hp * actor[:, None]) / 100
    ready = seen * np.exp(-angles / 10)
    aim = signed(ready.max(3))
    risk = signed(ready.max(2))
    flash = signed((full[:, :, :, 14] > 0) * alive)
    line = signed(rays.any(3) * alive)
    gear = change(full[:, :, :, 7] * alive) / 4500
    effects = np.stack([diff, count, opener, dead, gear], 2)
    pressure = np.stack([v[:, 1:] - v[:, :1] for v in (aim, risk, flash, line)], 2)
    np.testing.assert_allclose(diff, -signed(loss))
    for j in range(4):
        m = ok[:, j]
        assert np.all(alive[m, j + 1, :5].sum(1) > 0) and np.all(alive[m, j + 1, 5:].sum(1) > 0)
        print(TICKS[j], m.sum(), (loss[m, j].sum(1) > 0).sum(), (alive[m, j + 1].sum(1) < 9).sum())
    np.savez(FILE, s=s, state=state, y=y, hp=hp, ok=ok, effects=effects, pressure=pressure)


if __name__ == "__main__":
    main()
