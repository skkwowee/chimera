"""At a sampled gun kill, which participants can actually fire again?

Pull only prefixes for all 83 development demos. At the last five sample
times through the kill, record active weapon family, firing counters,
equipment and remaining primary and switch times. A timing diagnostic
checks the next shot after the kill on the same gun-ready roster. Demo
timers are observational proxies and do not establish perception. Only
past quantities are passed on. Per-demo files remain local. Use --pull
to refresh all extracts and no arguments to reuse verified inputs.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from estuaryrole16 import core
from fireclock16 import DemoParser, sources
from history16 import OUT, development
from reticleraw16 import FIELDS

ROOT = OUT / "havengun_local"
OFF = np.array([-32, -16, -8, -1, 0])
COLS = FIELDS[:8] + ["active_weapon_ammo", "is_in_reload", "health", "armor_value", "current_equip_value"]


def scan(job):
    path, name, ids, t, start = job
    dest = ROOT / (name + ".npz")
    if dest.exists() and "--pull" not in sys.argv:
        with np.load(dest) as check:
            if not np.isnan(check["x"][:, :, :, 10]).all(2).any():
                return
    times = np.maximum(t[:, None] + OFF, start[:, None])
    assert (times >= start[:, None]).all()
    parser = DemoParser(str(path))
    tab = parser.parse_ticks(
        ["active_weapon_name", "team_num", *COLS],
        ticks=np.unique(np.r_[start, times.ravel(), times.ravel() - 1]).tolist(),
    )
    tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    times[(times > start[:, None]) & ~np.isin(times, tab.index.get_level_values("tick"))] -= 1
    weapons = tab.active_weapon_name.fillna("").str.lower()
    code, items = pd.factorize(weapons, sort=True)
    tab["code"] = code
    x = np.zeros((len(t), len(OFF), 10, len(COLS) + 1), "f")
    buy = np.zeros((len(t), 10), "f")
    for s in np.unique(start):
        f = tab.loc[s]
        order = [j for team in (2, 3) for j in sorted(f.index[(f.team_num == team) & (f.health > 0)])]
        assert len(order) == 10
        take = start == s
        buy[take] = f.loc[order, "current_equip_value"].to_numpy()
        entry = tab.reindex(pd.MultiIndex.from_product([times[take].ravel(), order]))
        x[take] = entry[COLS + ["code"]].to_numpy(dtype="f", na_value=np.nan).reshape(-1, len(OFF), 10, x.shape[-1])
    np.savez(dest, ids=ids, tick=t, x=x, buy=buy, items=np.array(items, dtype=str))


def main():
    d = development()[0]
    z = core()
    r = z["r"]
    z["start"] = z["tick"] - np.rint(z["clock"] * 64).astype(int)
    z["live"] = z["x"][:, -1, :, 5] > 0
    anchor = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    ROOT.mkdir(exist_ok=True)
    group = d.iloc[r].groupby((d.series.astype(str) + "/" + d.demo).to_numpy()[r]).indices
    jobs = [
        (p, key.replace("/", "_"), group[key], z["tick"][group[key]], z["start"][group[key]])
        for p, key in sources()
        if key in group
    ]
    assert len(jobs) == len(group) == 83
    with ProcessPoolExecutor(max_workers=4) as ex:
        for k, _ in enumerate(ex.map(scan, jobs)):
            if k % 10 == 0:
                print(k, flush=True)
    x = np.zeros((len(r), len(OFF), 10, len(COLS) + 1), "f")
    buy = np.empty(z["live"].shape, "f")
    items = np.empty(z["live"].shape, "U64")
    for _, key, ix, t, _ in jobs:
        with np.load(ROOT / (key + ".npz")) as f:
            np.testing.assert_array_equal(f["ids"], ix)
            np.testing.assert_array_equal(f["tick"], t)
            x[ix] = f["x"]
            buy[ix] = f["buy"]
            items[ix] = f["items"][np.nan_to_num(x[ix, -1, :, -1]).astype(int)]
    np.testing.assert_array_equal(np.nan_to_num(x[:, :, :, 10]), z["x"][:, 2:, :, 5])
    np.testing.assert_array_equal(np.nan_to_num(x[:, -1, :, 8]), z["x"][:, -1, :, 8])
    assert np.isfinite(buy).all()
    now = x[:, -1]
    gun = ~pd.Series(items.ravel()).str.contains(
        "knife|bayonet|karambit|daggers|kukri|navaja|talon|stiletto|grenade|flashbang|molotov|incendiary|decoy|zeus|c4|explosive"
    ).to_numpy().reshape(items.shape)
    loaded = z["live"] & gun & (items != "") & (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    primary = now[:, :, 3] / 2 - now[:, :, 0] * 64
    switch = (now[:, :, 4] - now[:, :, 0]) * 64
    wait = np.maximum(np.nan_to_num(primary), np.nan_to_num(switch)).clip(0, 128)
    nextshot = np.full_like(wait, 999)
    log = np.load(OUT / "popfire-local.npz")["events"]
    log = log[(log[:, 2] >= 0) & (log[:, 4] == 1) & (log[:, 5] == 2)]
    for k, (j, t) in enumerate(zip(anchor, z["tick"], strict=True)):
        a, b = np.searchsorted(log[:, 0], [j, j + 1])
        lag = log[a:b, 1] - t
        ok = (lag > 0) & (lag <= 128)
        np.minimum.at(nextshot[k], log[a:b, 2][ok], lag[ok])
    rows = []
    for role, mask in dict(
        shooter=z["s"][:, None] == np.arange(10),
        carrier=z["x"][:, -1, :, 15] > 0,
        away=z["s"][:, None] != np.arange(10),
    ).items():
        for lo, hi in [(-1, 0), (0, 8), (8, 16), (16, 32), (32, 64), (64, 128)]:
            use = loaded & mask & (wait > lo) & (wait <= hi)
            rows.append(
                dict(
                    role=role,
                    lo=lo,
                    hi=hi,
                    n=use.sum(),
                    fired=(nextshot[use] <= 128).sum(),
                    early=(nextshot[use] < wait[use] - 1).sum(),
                    ready32=(nextshot[use] <= 32).sum(),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "havengun.csv", index=False)
    print(out.to_string(index=False))
    np.savez(OUT / "havengun-local.npz", r=r, tick=z["tick"], x=x, buy=buy, items=items, wait=wait, loaded=loaded)


if __name__ == "__main__":
    main()
