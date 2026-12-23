"""At a fresh shot, match a quiet opposing observer's screened shooter
with a screened nonfiring enemy on the same side. Match only through
the shot. Pre-rotation and outcome use the same frozen bearings."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import degrees, k
from crocoiteonairray16 import FILE, OUT, development, read
from crocoitepivotscore16 import score, units


def sample():
    z = read()
    with np.load(FILE) as f:
        for key in ("r", "i", "t"):
            np.testing.assert_array_equal(f[key], z[key])
        z.update(view=f["view"], veil=f["veil"], hs=f["off"])
    return z


def at(z, h):
    j = np.searchsorted(z["off"], h)
    assert z["off"][j] == h
    return z["x"][:, j]


def events(z):
    key = (100 * z["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][:, None]
    log = k.events()
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, _ = f["events"].T
    step = (kind == 3) & (src >= 0)
    log["step"] = np.sort((100 * r[step].astype(np.int64) + src[step]) * 10**7 + t[step])

    def count(name, lo, hi, clock=key):
        v = log[name]
        return np.searchsorted(v, clock + hi, "right") - np.searchsorted(v, clock + lo, "right")

    return count


def match(z):
    x = at(z, 0)
    count = events(z)
    shot = count("shot", -33, 0)
    n = len(x)
    ids = np.arange(n)
    src = z["i"]
    assert (count("shot", -1, 0)[ids, src] > 0).all()
    assert not count("shot", -33, -1)[ids, src].any()
    live = np.logical_and.reduce([at(z, t)[:, :, 5] > 0 for t in (-16, -8, -1, 0)])
    invisible = ~z["view"][:, :4].any(1)
    theta = degrees(x)

    def facing(h):
        v = x.copy()
        v[:, :, 3:5] = at(z, h)[:, :, 3:5]
        return degrees(v)

    prev = facing(-16) - theta
    vec = x[:, None, :, :3] - x[:, :, None, :3]
    dist = np.linalg.norm(vec, axis=3)
    vec /= dist[:, :, :, None].clip(1)
    speed = np.linalg.norm(x[:, :, :3] - at(z, -8)[:, :, :3], axis=2)
    enemy = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    ok = enemy & live[:, None, :] & invisible & (theta >= 20) & (theta <= 135) & (dist < 1400)
    quiet = live & (shot == 0) & (x[:, :, 14] <= 0) & (count("take", -33, 0) == 0)
    a, u = np.where(quiet & ok[ids, :, src])
    i = src[a]
    allowed = ok[a, u] & (shot[a] == 0)
    dot = (vec[a, u] * vec[a, u, i, None, :]).sum(2)
    da = np.abs(theta[a, u] - theta[a, u, i, None])
    dr = np.abs(dist[a, u] - dist[a, u, i, None])
    ds = np.abs(speed[a] - speed[a, i, None])
    dp = np.abs(prev[a, u] - prev[a, u, i, None])
    allowed &= (dot < 0.8) & (da <= 35) & (dr <= 550) & (ds <= 24) & (dp <= 10)
    cost = da / 20 + dr / 350 + ds / 12 + dp / 5
    c = np.where(allowed, cost, np.inf).argmin(1)
    okrow = np.flatnonzero(allowed.any(1))
    strict = (
        (da[okrow, c[okrow]] <= 20)
        & (dr[okrow, c[okrow]] <= 350)
        & (ds[okrow, c[okrow]] <= 12)
        & (dp[okrow, c[okrow]] <= 5)
    )
    a, u, i, c = [v[okrow] for v in (a, u, i, c)]
    intact = (x[a, :, 5] > 0).all(1)
    give = count("give", -1, 0)[a, i] > 0
    solo = shot[a].sum(1) == 1
    clean = count("take", -65, 0)[a].sum(1) == 0
    first = np.unique(z["r"][a], return_index=True)[1]
    initial = np.isin(np.arange(len(a)), first)
    return dict(a=a, u=u, i=i, c=c, strict=strict, intact=intact, give=give, solo=solo, clean=clean, initial=initial)


def main():
    z = sample()
    d = development()[0]
    p = match(z)
    a, u, i, c = [p[k] for k in ("a", "u", "i", "c")]
    print(len(a), p["strict"].sum(), p["clean"].sum(), flush=True)
    ids, r = np.unique(z["r"][a], return_inverse=True)
    plan = units(
        dict(r=ids),
        r,
        dict(
            all=a >= 0,
            close=p["strict"],
            quiet=p["solo"],
            clean=p["clean"],
            hit=p["give"],
            miss=~p["give"],
            intact=p["intact"],
            first=p["initial"],
            isolated=p["solo"] & p["clean"],
        ),
    )
    end = np.minimum(z["remaining"][a], z["plant"][a] - z["t"][a] - 1)
    x = at(z, 0)[a]

    def face(h):
        v = x.copy()
        v[:, :, 3:5] = at(z, h)[a, :, 3:5]
        return degrees(v)[np.arange(len(a)), u]

    count = events(z)
    rows = []
    for lo, hi in ((-32, -16), (-16, 0), (0, 8), (0, 16), (0, 24), (0, 32), (0, 48), (0, 64)):
        old, now = face(lo), face(hi)
        valid = (end >= hi) & (at(z, hi)[a, u, 5] > 0) & (at(z, lo)[a, u, 5] > 0)

        def outcomes(j, valid=valid, old=old, now=now, hi=hi):
            ii = np.arange(len(a))
            diff = old[ii, j] - now[ii, j]
            turn = valid & (diff >= 12)
            key = (100 * z["r"][a].astype(np.int64) + 10 * u + j) * 10**7 + z["t"][a]
            reply = count("pair", 0, np.minimum(128, end), key) > 0
            follow = count("pair", hi, np.minimum(128, end), key) > 0
            return np.c_[turn, valid & (now[ii, j] < 10), np.where(valid, diff, 0), reply, turn & follow].astype(float)

        out = dict(shooter=outcomes(i), other=outcomes(c))
        names = ["turn", "align", "degrees", "reply", "chain"]
        if hi <= 0:
            out = {k: v[:, :3] for k, v in out.items()}
            names = names[:3]
        score(rows, d, plan, "observed", str(lo) + "to" + str(hi), out, names, "other")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonairpair.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
