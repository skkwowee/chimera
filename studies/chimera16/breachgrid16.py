"""Development preplant casualty sets and C4 position at five seconds.

Compress 2,051 ordered firearm outcomes to the 56 sets of up to two
deaths. Keep the rest of the game state at cutoff. Actual deaths and
C4 endpoints are labels only. An already recorded plant by the horizon
takes priority over position. Otherwise require a sampled live carrier
within 600 route units and record any live CT within 900 of the same
site. These distance bands are exploratory and do not imply visibility.
"""

import numpy as np
import pandas as pd
from commitjoint16 import data
from defuseaudit16 import round_limits
from firstrike16 import J
from history16 import OUT, development, load_forecasts
from pressplant16 import targets_and_last
from scipy.sparse import csr_matrix
from volleyfirst16 import folds
from volleygrid16 import SECOND, read

A, B = np.triu_indices(10, 1)
MASK = np.r_[np.zeros((1, 10)), np.eye(10), np.eye(10)[A] + np.eye(10)[B]]
CODE = np.zeros((10, 10), int)
CODE[A, B] = CODE[B, A] = np.arange(11, 56)
SLOTS = CODE[J[:, None], J[SECOND]]
assert (SLOTS >= 11).all()
PROJ = csr_matrix(np.eye(56, dtype="f")[SLOTS].reshape(2000, 56))
ONE = csr_matrix(np.eye(56)[1 + J])


def grid():
    with np.load(OUT / "breachgrid-local.npz") as z:
        return dict(z)


def mass(split, r, live):
    with np.load(OUT / f"triggerjoint-{split}-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        q = z["pooled"]
    with np.load(OUT / f"reticledir-{split}-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        base = z["support"]
    with np.load(OUT / f"replymix-{split}-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        one, two = z["single"], z["two"]
    np.testing.assert_allclose(q[:, :50], one + two.sum(2), atol=1e-6)

    def integrate(first):
        ratio = first[:, :50] / q[:, :50].clip(min=1e-90)
        p = (one * ratio) @ ONE
        for start in range(0, len(p), 512):
            j = slice(start, start + 512)
            both = two[j].astype(float) * ratio[j, :, None]
            p[j] += both.reshape(len(both), -1) @ PROJ
        p[:, 0] = first[:, 50]
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        p /= p.sum(1, keepdims=True)
        assert not ((p @ MASK)[~live] > 0).any()
        return p

    pressure = integrate(base)
    attack = integrate(q)
    np.savez(OUT / f"breachgrid-{split}-local.npz", r=r, pressure=pressure, attack=attack)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    g, t = data()
    r = t["r"]
    m = read()
    np.testing.assert_array_equal(r, m["r"])
    a, b = m["k"], m["l"]
    code = np.select([b >= 0, a >= 0], [CODE[J[a], J[b]], 1 + J[a]], default=0)
    assert not MASK[code][~g["live"]].any()
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, :, :, 0].astype(bool)
    delay, site, _, _, _ = targets_and_last(d, h, r, inv)
    end = round_limits(d)[r]
    after = t["after"]
    has = after >= 0
    assert (delay * 64 <= end)[np.isfinite(delay)].all()
    with np.load(OUT / "pressgrid-local.npz") as z:
        loc = after.clip(min=0)
        live = z["live"][loc] & has[:, None]
        carrier = z["carrier"][loc] & has[:, None]
        dist = z["dist"][loc, :, -1, :, 0]
        nav = z["nav"][loc, :, -1]
    assert not (carrier & ~live).any()
    now = g["carrier"]
    current = (g["route"] * now[:, None]).sum(2)
    already = now.any(1) & (current.min(1) <= 600)
    carried = (dist * carrier[:, None]).sum(2)
    k = carried.argmin(1)
    i = np.arange(len(r))
    ct = live[:, 5:] & (dist[i, k, 5:] <= 900)
    local = carrier.any(1) & (carried.min(1) <= 600)
    planted = delay <= 5
    state = np.select([planted, local & ~ct.any(1), local], [3, 2, 1], default=0)
    zone = np.where(planted, site, k)
    choice = np.where(state > 0, np.where(zone == t["site"], 0, 1), -1)
    assert not (local & planted).any()
    unknown = ~has & (end >= 320) & ~planted
    fallback = (live & ~nav[i, k]).any(1)
    np.savez(
        OUT / "breachgrid-local.npz",
        r=r,
        code=code,
        state=state,
        choice=choice,
        already=already,
        unknown=unknown,
        delay=delay,
        site=site,
        ending=end < 320,
        fallback=fallback,
        actual=np.where(state > 0, zone, -1),
    )
    rows = []
    for key, sel in dict(
        all=r >= 0,
        away=~already,
        near=already,
        held=now.any(1),
        dropped=~now.any(1),
        traded=(b >= 0) & (J[a] // 5 != J[b] // 5),
        two=(b >= 0),
        early=end < 320,
        missing=unknown,
    ).items():
        for v, label in enumerate(["other", "guarded", "open", "plant"]):
            idx = sel & (state == v)
            rows.append(
                dict(
                    scope=key,
                    label=label,
                    total=sel.sum(),
                    n=idx.sum(),
                    rate=idx.sum() / sel.sum(),
                    fallback=(fallback & idx & ~planted).sum(),
                    t_win=d.win.to_numpy()[r[idx]].mean() if idx.any() else np.nan,
                )
            )
    for split in ["strict", "maps", "teams", "extra"]:
        use, _ = folds(d, r, n, split)
        mass(split, r[use], g["live"][use])
        print(split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "breachgrid.csv", index=False)
    print(df.head(8).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
