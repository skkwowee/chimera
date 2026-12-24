"""Assign past reports to sources. Compare player turns against fixed prior world bearings."""

import numpy as np
from crocoiteeuclasecleatcount16 import OUT, data, read, relay, store
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclaserelaypair16 import axis, project


def damage(n):
    with np.load(OUT / "popfire-local.npz") as log:
        r, t, g, v, gun, kind, dmg = log["events"].T
    ok = (kind == 0) & (gun == 1) & (dmg > 0) & (g >= 0) & (v >= 0) & (g // 5 != v // 5)
    keys = np.sort((100 * r[ok].astype(np.int64) + 10 * g[ok] + v[ok]) * 10**7 + t[ok])
    start = (100 * n["r"][:, None].astype(np.int64) + np.arange(100)) * 10**7 + n["tick"][:, None]

    def interval(lag):
        return (np.searchsorted(keys, start - lag, "right") > np.searchsorted(keys, start - lag - 16, "right")).reshape(
            -1, 10, 10
        )

    return np.stack([interval(16), interval(0)], 3)


def main():
    b, d, src, n, f, a, count, route = data()
    p = read("pair", relay)
    i, j, h = p["i"], p["j"], p["h"]
    x = n["x"].astype(float)
    z = x[i, :, j]
    opponent = x[i, :, h]
    forward = axis(z)

    def fixed(q):
        diff = opponent[:, q, 2:5] - z[:, q, 2:5]
        diff[:, 2] += 45 - 14 * opponent[:, q, 7] - 64 + 18 * z[:, q, 7]
        return diff / np.linalg.norm(diff, axis=1).clip(1)[:, None]

    def closing(q, u):
        bearing = fixed(q)
        return (project(forward[:, q], bearing) - project(forward[:, u], bearing)).clip(-30, 30) / 30

    pre = closing(0, 1)
    now = closing(1, 3)
    alt = rotate(f["live"])[i, h]
    slots = np.arange(10)
    peers = (slots // 5 == j[:, None] // 5) & (slots != j[:, None]) & f["live"][i]
    hurt = damage(n)
    recent = n["cue"].reshape(len(x), 2, 16, 10, 2).any(2)

    def channel(g):
        shot, step = recent[i, :, g].transpose(2, 0, 1)
        own = hurt[i, g, j]
        ally = (hurt[i, g] & peers[:, :, None]).any(1)
        return np.stack([step & ~shot, shot & ~own & ~ally, own, ally], 2)

    report = channel(h)
    wrong = channel(alt)
    enemy = f["live"][i] & (slots // 5 != j[:, None] // 5)
    wounded = (hurt[i].any(1) & peers[:, :, None]).any(1)
    own = hurt[i[:, None], np.arange(10)[None, :], j[:, None]].any(1)
    team = (recent[i] * enemy[:, None, :, None]).sum(2).reshape(len(i), 4)
    control = np.c_[pre, now, now - pre, abs(pre), abs(now), wounded, own, team]
    np.savez(store("cue"), report=report, wrong=wrong, control=control, pre=pre, now=now)
    print(report.sum(0), len(i))


if __name__ == "__main__":
    main()
