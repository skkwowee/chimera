"""First firearm discharge after 32 empty ticks per player, age 64..95.
Keep exact fire_bullets matches only; subsequent shots have no role in
selection. Same field order as bulletpose. Listener channels for all
other slots: next shot (+1..64), previous shot age (1..32), simultaneous
shot, next hit on shooter (+1..64), incoming hit lag+1 (1..65).
All times relative to onset, zero absent. Reply outcomes are labels.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from bulletpose16 import FIELDS
from fireclock16 import GUNS, OUT, DemoParser, development, sources
from history16 import load_forecasts


def parse(args):
    path, key, rows, group = args
    result = np.zeros((len(rows), 10, 1 + len(FIELDS)), np.float32)
    replies = np.zeros((len(rows), 10, 10, 5), np.int16)
    parser = DemoParser(str(path))
    events = dict(parser.parse_events(["weapon_fire", "fire_bullets", "player_hurt"]))
    gun = events["weapon_fire"]
    gun = gun[gun.weapon.str.removeprefix("weapon_").isin(GUNS)].sort_values("tick", kind="stable").copy()
    gun["onset"] = gun.groupby("user_steamid").tick.diff().fillna(999) > 32
    hurt = events["player_hurt"]
    hurt = hurt[(hurt.dmg_health > 0) & hurt.weapon.str.removeprefix("weapon_").isin(GUNS)]
    keys = ["tick", "user_steamid"]
    b = events["fire_bullets"].reindex(columns=keys + FIELDS).dropna(subset=FIELDS[:9]).drop_duplicates(keys)
    for name in FIELDS:
        b[name] = pd.to_numeric(b[name], errors="coerce").astype(float).fillna(-1)
    gun = gun.merge(b, on=keys, how="left", validate="m:1")
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    roster = parser.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    total = 0
    for k, ix in rows.groupby("round").indices.items():
        start, end = bounds[k - 1]
        first = roster[roster.tick == start]
        ids = pd.Index([str(uid) for side in (2, 3) for uid in sorted(first[first.team_num == side].steamid)])
        assert len(ids) == 10
        now = start + 64 * rows.seconds.to_numpy()[ix]
        ev = gun[(gun.tick >= start) & (gun.tick <= end)]
        slot = ids.get_indexer(ev.user_steamid.astype(str))
        times = ev.tick.to_numpy(dtype=int)
        age = now[:, None] - times[None]
        r, e = np.where((age >= 64) & (age <= 95) & (slot[None] >= 0) & ev.onset.to_numpy()[None])
        total += len(r)
        assert len(np.unique(r * 10 + slot[e])) == len(r)
        if not len(r):
            continue
        h = hurt[(hurt.tick >= start) & (hurt.tick <= end)]
        att = ids.get_indexer(h.attacker_steamid.astype(str))
        vic = ids.get_indexer(h.user_steamid.astype(str))
        ticks = h.tick.to_numpy(dtype=int)
        payload = ev[FIELDS].to_numpy()
        for u, v in zip(r, e, strict=True):
            if not np.isfinite(payload[v]).all():
                continue
            i = slot[v]
            result[ix[u], i] = np.r_[age[u, v] + 1, payload[v]]
            z = replies[ix[u], i]
            delta = times - times[v]
            delay = ticks - times[v]
            for channel, who, lag, valid in [
                (0, slot, delta, (delta > 0) & (delta <= 64)),
                (1, slot, -delta, (delta < 0) & (delta >= -32)),
                (2, slot, np.ones_like(delta), delta == 0),
                (3, att, delay, (vic == i) & (delay > 0) & (delay <= 64)),
                (4, vic, delay + 1, (att == i) & (delay >= 0) & (delay <= 64)),
            ]:
                good = valid & (who >= 0) & (who != i)
                z[:, channel] = 99
                np.minimum.at(z[:, channel], who[good], lag[good])
            z[z == 99] = 0
    return (
        rows.index.to_numpy(),
        result,
        replies,
        dict(group=group, demos=1, onsets=total, matched=(result[..., 0] > 0).sum()),
    )


def main():
    d, _, _, _ = development()
    n = len(load_forecasts()[0])
    names = d.series.astype(str) + "/" + d.demo
    groups = d.groupby(names).indices
    jobs = [
        (path, name.replace("/", "_"), d.iloc[groups[name]], "scored" if groups[name][0] < n else "extra")
        for path, name in sources()
        if name in groups
    ]
    assert len(jobs) == len(groups) == 83
    result = np.full((len(d), 10, 1 + len(FIELDS)), np.nan, np.float32)
    replies = np.zeros((len(d), 10, 10, 5), np.int16)
    reports = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for k, (ix, z, y, report) in enumerate(pool.map(parse, jobs), 1):
            result[ix] = z
            replies[ix] = y
            reports.append(report)
            if k % 10 == 0:
                print(k, len(jobs), sum(v["matched"] for v in reports), flush=True)
    assert np.isfinite(result).all()
    counts = np.load(OUT / "fireclock-local.npz")["counts"]
    present = result[..., 0] > 0
    assert (counts[:, 1][present] > 0).all()
    assert ((replies >= 0) & (replies <= np.array([64, 32, 1, 64, 65]))).all()
    assert not replies[~present].any()
    table = pd.DataFrame(reports).groupby("group").sum()
    enemy = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    for group, x in [("scored", slice(0, n)), ("extra", slice(n, None))]:
        for c, key in enumerate(["reply", "prior", "same", "hit_back", "incoming"]):
            table.loc[group, key] = ((replies[x, ..., c] > 0) & enemy).sum()
    print(table.to_string())
    np.save(OUT / "burstpose-local.npy", result)
    np.save(OUT / "burstreply-local.npy", replies)
    table.to_csv(OUT / "burstpose.csv")


if __name__ == "__main__":
    main()
