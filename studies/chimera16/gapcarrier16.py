"""As-of opening inventory and site location on both sides of the tick.
Planting is a proxy only: a living carrier holding the C4 in a bomb zone.
No assumption that activation has started. No observed live carrier is
not proof of a drop. Distinguish an observed carrier death from a missing
or previously unheld bomb. No future inventory is imputed. The zone
flag is observed almost exclusively for C4 carriers and cannot determine
other players' geometric site occupancy.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from zones16 import ZONE, DemoParser, sources


def extract(path, rows, starts, ticks, hp):
    parser = DemoParser(str(path))
    cols = ["team_num", "health", "inventory", "active_weapon_name", "is_bomb_planted", ZONE]
    z = parser.parse_ticks(cols, ticks=np.unique(np.r_[starts, ticks.ravel()]).tolist())
    z = z[z.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    records = {k: np.zeros_like(hp, bool) for k in ("carrier", "zone", "equipped", "available", "phase")}
    for ix in rows.groupby("round").indices.values():
        initial = z.loc[starts[ix[0]]]
        ids = [u for team in (2, 3) for u in sorted(initial.index[(initial.team_num == team) & (initial.health > 0)])]
        assert len(ids) == 10 and len(set(ids)) == 10
        state = z.reindex(pd.MultiIndex.from_product([ticks[ix].ravel(), ids]))
        np.testing.assert_array_equal(state.health.fillna(0).to_numpy().reshape(-1, 2, 10), hp[ix])
        live = state.health > 0
        assert state.loc[live, ZONE].isin([True, False]).all()

        def flag(x, live=live):
            return x.where(live, False).to_numpy(dtype=bool).reshape(-1, 2, 10)

        records["carrier"][ix] = flag(state.inventory.map(lambda q: isinstance(q, list) and "C4 Explosive" in q))
        records["available"][ix] = flag(state.inventory.map(lambda q: isinstance(q, list)))
        records["zone"][ix] = flag(state[ZONE])
        records["equipped"][ix] = flag(state.active_weapon_name.fillna("").eq("C4 Explosive"))
        records["phase"][ix] = state.is_bomb_planted.eq(True).to_numpy(dtype=bool).reshape(-1, 2, 10)
    return records


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "gaplivecache-local.npz") as f:
        r, tick, x = f["r"], f["tick"], f["x"][:, -2:]
        np.testing.assert_array_equal(f["lags"][-2:], [1, 0])
    d = d.iloc[r].reset_index(drop=True)
    names = d.series.astype(str) + "/" + d.demo
    hp = x[:, :, :, 5]
    ticks = tick[:, None] + [-1, 0]
    out = OUT / "gapcarrier_local"
    out.mkdir(exist_ok=True)
    done = set()
    results = {}
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        key = name.replace("/", "_")
        file = out / (key + ".npz")
        current = False
        if file.exists():
            with np.load(file) as cached:
                current = "version" in cached and cached["version"].item() == 2
        if not current:
            starts = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"][d["round"].to_numpy()[ix] - 1, 0]
            assert (starts < ticks[ix, 0]).all()
            data = extract(path, d.iloc[ix], starts, ticks[ix], hp[ix])
            tmp = file.with_suffix(".pending.npz")
            np.savez_compressed(tmp, version=2, r=r[ix], tick=tick[ix], hp=hp[ix], **data)
            tmp.replace(file)
        with np.load(file) as f:
            for k, v in dict(r=r, tick=tick, hp=hp).items():
                np.testing.assert_array_equal(f[k], v[ix])
            for k in ("carrier", "zone", "equipped", "available", "phase"):
                if k not in results:
                    results[k] = np.zeros_like(hp, bool)
                results[k][ix] = f[k]
        done.add(name)
        if len(done) % 5 == 0:
            print(len(done), names.nunique(), flush=True)
    assert done == set(names)
    planted = results.pop("phase").any(2)
    np.testing.assert_array_equal(planted, x[:, :, :, 13].max(2) > 0)
    c = results["carrier"]
    zone = results["zone"]
    active = results["equipped"]
    live = hp > 0
    assert not c[:, :, 5:].any()
    died = (c[:, 0] & ~live[:, 1]).any(1)
    planting = c & active & zone & ~planted[:, :, None]
    records = []
    live_pre = c[:, 0].any(1)
    pickup = ~live_pre & c[:, 1].any(1)
    swap = live_pre & c[:, 1].any(1) & ~(c[:, 0] & c[:, 1]).any(1)
    assert not (c & ~live).any()
    for split, mask in [("scored", r < n), ("extra", r >= n)]:
        for time in (0, 1):
            pre = mask & ~planted[:, time]
            amount = c[:, time].sum(1)
            missing = pre & (amount == 0)
            records.append(
                dict(
                    split=split,
                    lag=1 - time,
                    n=mask.sum(),
                    preplant=pre.sum(),
                    unique=(pre & (amount == 1)).sum(),
                    multiple=(pre & (amount > 1)).sum(),
                    unheld=missing.sum(),
                    missing_inventory=(pre & (~results["available"][:, time] & live[:, time]).any(1)).sum(),
                    post_carrier=(mask & planted[:, time] & (amount > 0)).sum(),
                    in_zone=(c[:, time] & zone[:, time])[pre].any(1).sum(),
                    noncarrier_zone=(zone[:, time] & ~c[:, time])[mask].sum(),
                    prior_unheld=(missing & ~live_pre).sum() if time else None,
                    new_unheld_alive=(missing & live_pre & ~died).sum() if time else None,
                    pickup=(pre & pickup).sum() if time else None,
                    changed_holder=(pre & swap).sum() if time else None,
                    equipped=active[pre, time].any(1).sum(),
                    planting_proxy=planting[pre, time].any(1).sum(),
                    unheld_after_death=(missing & died).sum() if time else None,
                    carrier_died=(pre & died).sum() if time else None,
                )
            )
    table = pd.DataFrame(records)
    print(table.to_string(index=False), flush=True)
    cache = OUT / "gapcarrier-local.npz"
    tmp = cache.with_suffix(".pending.npz")
    np.savez_compressed(tmp, r=r, tick=tick, planted=planted, planting=planting, **results)
    tmp.replace(cache)
    table.to_csv(OUT / "gapcarrier.csv", index=False)


if __name__ == "__main__":
    main()
