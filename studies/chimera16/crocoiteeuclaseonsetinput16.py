"""Exact quiet-gap firearm and footstep onsets. All features through clock."""

import numpy as np
from crocoiteeuclasecuesight16 import aligned
from crocoiteeuclaseexitgrid16 import OUT
from crocoiteeuclasefirenet16 import GRID, ROOT, sample
from crocoiteeuclaseray16 import degrees, grid
from crocoitephenakiteroll16 import RAY

FILE = ROOT / "crocoiteeuclaseonsetinput-local.npz"


def keys():
    with np.load(OUT / "popfire-local.npz") as f:
        rnd, tick, src, dst, gun, kind, hp = f["events"].T
    result = {}
    for name, mask in (("fire", (kind == 2) & (gun == 1)), ("foot", kind == 3)):
        ok = mask & (src >= 0)
        stream = np.sort((100 * rnd[ok].astype(np.int64) + src[ok]) * 10**7 + tick[ok])
        result[name] = stream
        result[name + "_start"] = stream[np.r_[True, np.diff(stream) > 32]]
    return result


def main():
    z = sample()
    s, q, j, path = grid(z)
    log = keys()
    with np.load(GRID) as a, np.load(RAY) as c:
        t, u, v, live = a["t"], a["u"], a["v"], a["live"]
        np.testing.assert_array_equal(a["q"], q[t])
        np.testing.assert_array_equal(a["j"], j[t])
        np.testing.assert_array_equal(c["s"], s)
        lines = aligned(z, s, c)
        rays = lines[q[:, None], 4 * j[:, None] + np.arange(5)]
    clock = (
        (100 * z["r"][s[q], None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s[q], None] + 32 * (1 + j[:, None])
    )

    def age(stream):
        return (clock - np.r_[-(10**16), stream][np.searchsorted(stream, clock, "right")]).clip(max=256)

    shot = age(log["fire"])
    start = age(log["fire_start"])
    foot = age(log["foot_start"])
    again = (shot < 32) & (start >= 32)
    first = start < 32
    out = dict(shot=shot, start=start, foot=foot)
    ix, h = np.where(live)
    r = t[ix]
    print("ages", np.histogram(start, bins=[0, 8, 16, 24, 32, 257])[0])
    for name, i, k in (("own", u[ix], v[ix, h]), ("rival", v[ix, h], u[ix])):
        which = start[r, k]
        pre = (3 - which // 8).clip(0, 3)
        view = np.zeros(len(ix), bool)
        delta = np.zeros(len(ix), "f")
        align = delta.copy()
        dist = delta.copy()
        for l in range(4):
            sel = pre == l
            p = r[sel], i[sel], k[sel]
            x = path[:, l]
            fixed = x.copy()
            fixed[:, :, 3:5] = path[:, -1, :, 3:5]
            initial = degrees(x)[p]
            final = degrees(fixed)[p]
            delta[sel] = (initial - final).clip(-30, 30) / 30
            align[sel] = np.exp(-final / 12) - np.exp(-initial / 12)
            view[sel] = rays[:, l][p] & (initial <= 45) & (x[p[0], p[1], 14] <= 0)
            dist[sel] = np.linalg.norm(x[p[0], p[1], :3] - x[p[0], p[2], :3], axis=1)
        age_self = start[r, i]
        rate = (age_self < 32) * np.exp(-age_self / 16)
        cols = [
            first[r, i],
            again[r, i],
            rate,
            shot[r, i] < 8,
            (shot[r, i] >= 8) & (shot[r, i] < 32),
            which < 32,
            which < 16,
            (which >= 16) & (which < 32),
            view,
            delta,
            align,
            dist <= 1200,
            foot[r, k] < 32,
        ]
        data = np.zeros((*live.shape, len(cols)), "f")
        data[ix, h] = np.column_stack(cols)
        out[name] = data
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
