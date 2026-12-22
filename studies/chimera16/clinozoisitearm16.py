"""Clinozoisite. Align development weapon observations to injury ticks.

Only the earlier Estuary sample contains the extra timer fields.
Join by round and tick, checking duplicate poses and HP for every
live player at injury. Estuary required a living attacker, nearby
potential helper, another defending player and prior pose history.
Presence is fixed at the injury for all subsequent landmarks. Missing
observations have zero new features. All matched models receive
the presence flag, including their comparisons.

Use current weapon family and estimated usable ammo. Delay proxies
use Estuary's 128-units-per-second primary timer and demo game time.
Later ages merely age the initial delay and retain the initial gun.
Switching and continued firing can invalidate those assumptions.
Compute time to next gunshot as a separate audit only. All ten
players' inventory and action data are spectator information.
"""

import numpy as np
import pandas as pd
from history16 import OUT
from rhenitebank16 import load

FAMILY = (
    ("awp",),
    ("ssg 08",),
    ("ak-47",),
    ("m4a4", "m4a1-s"),
    ("aug", "famas", "galil ar"),
    ("desert eagle",),
    ("glock-18", "usp-s", "p2000", "p250", "cz75-auto", "five-seven", "tec-9", "dual berettas"),
    ("mp9", "mac-10", "mp7", "mag-7", "nova", "xm1014"),
)


def align(z):
    with np.load(OUT / "estuarygun-local.npz") as f:
        rows = pd.MultiIndex.from_arrays([f["r"], f["tick"]])
        ok = ~rows.duplicated()
        to = np.flatnonzero(ok)[rows[ok].get_indexer(rows)]
        for k in ("loaded", "items", "wait", "x"):
            a = f[k]
            np.testing.assert_array_equal(a, a[to])
        ix = rows[ok].get_indexer(pd.MultiIndex.from_arrays([z["r"], z["tick"]]))
        match = ix >= 0
        i = np.flatnonzero(ok)[ix.clip(0)]
        raw = f["x"][i]
        gun = f["items"][i]
        wait = f["wait"][i]
        loaded = f["loaded"][i]
    live = z["ten_live"]
    use = live & match[:, None]
    w = use & (z["age"] == 0)[:, None]
    np.testing.assert_array_equal(raw[:, -1, :, 10][w], z["data"][:, :, 0][w])
    now = np.nan_to_num(raw[:, -1])
    old = np.nan_to_num(raw[:, 1])
    family = np.stack([np.isin(gun, g) for g in FAMILY], 2)
    ready = np.stack([loaded, now[:, :, 9] > 0, (now[:, :, 8] <= 3) & loaded, now[:, :, 8].clip(0, 35) / 35], 2)
    left = (wait - z["age"][:, None]).clip(0, 128)
    different = now[:, :, -1] != old[:, :, -1]
    delay = np.stack(
        [
            left / 64,
            (left > 0) & loaded,
            (left > 8) & loaded,
            (left > 32) & loaded,
            np.exp(-left / 6) * loaded,
            different,
        ],
        2,
    )
    firing = np.stack(
        [
            now[:, :, 1].clip(0, 12) / 12,
            now[:, :, 2].clip(0, 1),
            now[:, :, 5].clip(0, 12) / 12,
            now[:, :, 7].clip(0, 1),
            now[:, :, 1] > old[:, :, 1],
            (now[:, :, 1] > 0) & loaded,
        ],
        2,
    )
    extra = np.concatenate([family, ready, delay, firing], 2).astype("f") * use[:, :, None]
    assert np.isfinite(extra).all() and extra.shape[-1] == 24
    return dict(match=match, extra=extra, wait=np.where(use, left, 0), gun=np.where(use, gun, ""), loaded=loaded & use)


def shots(z):
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    e = e[(e[:, 2] >= 0) & (e[:, 4] == 1) & (e[:, 5] == 2)]
    lo, hi = np.searchsorted(e[:, 0], [z["r"], z["r"] + 1])
    n = hi - lo
    r = np.repeat(np.arange(len(n)), n)
    ix = np.arange(len(r)) + (lo + n - n.cumsum())[r]
    dt = e[ix, 1] - z["tick"][r] - z["age"][r]
    ok = (dt > 0) & (dt <= 128)
    nextshot = np.full(z["ten_live"].shape, 999)
    np.minimum.at(nextshot, (r[ok], e[ix[ok], 2]), dt[ok])
    np.testing.assert_array_equal(nextshot <= 32, z["ten_y"][:, :, 3])
    return nextshot


def main():
    z = load()
    a = align(z)
    first = shots(z)
    rows = []
    for age in (0, 16, 32):
        base = (z["age"] == age)[:, None] & a["loaded"]
        for name, group in dict(all=True, awp=a["gun"] == "awp", other=a["gun"] != "awp").items():
            for lo, hi in [(-1, 0), (0, 8), (8, 32), (32, 128)]:
                m = base & group & (a["wait"] > lo) & (a["wait"] <= hi)
                rows.append(
                    dict(
                        age=age,
                        scope=name,
                        low=lo,
                        high=hi,
                        n=m.sum(),
                        shot=(first[m] <= 32).sum(),
                        shot2=(first[m] <= 128).sum(),
                        early=(first[m] < a["wait"][m] - 1).sum(),
                        death=z["ten_y"][:, :, 2][m].sum(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "clinozoisitearm.csv", index=False)
    print(df.query("age==0 and scope=='all'").to_string(index=False))


if __name__ == "__main__":
    main()
