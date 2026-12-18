"""Future labels only. First firearm HP loss per victim, with preceding HP and hitgroup."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import GUNS, DemoParser, sources
from history16 import OUT, development, load_forecasts


def extract(job):
    path, key, rows = job
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    demo = DemoParser(str(path))
    ev = demo.parse_event("player_hurt")
    ev = ev[ev.dmg_health > 0].sort_values("tick", kind="stable").copy()
    ev["gun"] = ev.weapon.str.removeprefix("weapon_").isin(GUNS)
    roster = demo.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    result = np.zeros((len(rows), 10, 9), np.int16)
    opening = np.zeros((len(rows), 9), np.int16)
    for k, ix in rows.groupby("round").indices.items():
        start, end = bounds[k - 1]
        first = roster[roster.tick == start].sort_values(["team_num", "steamid"])
        ids = pd.Index(first.steamid.astype(str))
        assert ids.is_unique and len(ids) == 10
        f = ev[(ev.tick > start) & (ev.tick <= end)]
        a = ids.get_indexer(f.attacker_steamid.astype(str))
        b = ids.get_indexer(f.user_steamid.astype(str))
        hp = f.health.to_numpy(int).clip(0, 100)
        raw = f.dmg_health.to_numpy(int)
        tick = f.tick.to_numpy(int)
        hit = (
            f.hitgroup.map(
                {
                    "head": 1,
                    "chest": 2,
                    "stomach": 3,
                    "left_arm": 4,
                    "right_arm": 5,
                    "left_leg": 6,
                    "right_leg": 7,
                    "neck": 8,
                }
            )
            .fillna(0)
            .to_numpy(int)
        )
        armor = f.dmg_armor.to_numpy(int)
        before = first.health.to_numpy(int).copy()
        now = start + 64 * rows.seconds.to_numpy()[ix]
        multi = f.duplicated(["tick", "user_steamid"], keep=False).to_numpy()
        for i, j, t, hp1, amount, group, arm, gun, tie in zip(
            a, b, tick, hp, raw, hit, armor, f.gun, multi, strict=True
        ):
            if j < 0:
                continue
            hp0 = before[j]
            before[j] = hp1
            if not gun or i < 0 or i // 5 == j // 5:
                continue
            fields = [i, j, hp0, hp1, amount, group, arm, tie]
            if not opening[ix[0], 0]:
                opening[ix] = [t - start, *fields]
            lag = t - now
            use = (lag > 0) & (lag <= 192) & (result[ix, j, 0] == 0)
            result[ix[use], j, 0] = lag[use]
            result[ix[use], j, 1:] = fields
    return rows.index.to_numpy(), result, opening


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    jobs = [(path, name.replace("/", "_"), d.iloc[groups[name]]) for path, name in sources() if name in groups]
    result = np.full((len(d), 10, 9), -1, np.int16)
    opening = np.full((len(d), 9), -1, np.int16)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for ix, v, o in pool.map(extract, jobs):
            result[ix] = v
            opening[ix] = o
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    t = np.where(gun > 0, gun, 999).min(1)
    np.testing.assert_array_equal(result[..., 0], np.where(t < 999, t, 0))
    r, j = np.where(t < 999)
    f = result[r, j]
    np.testing.assert_array_equal(gun[r, f[:, 1], j], f[:, 0])
    assert (opening[:, 0] >= 0).all()
    np.savez(OUT / "hitdepth-labels-local.npz", first=result, opening=opening)
    rows = []
    for name, mask in [("scored", r < n), ("extra", r >= n)]:
        lag, i, b, prev, hp, raw, group, armor, tie = f[mask].T
        rows.append(
            dict(
                group=name,
                hits=len(i),
                multi=tie.sum(),
                head=(group == 1).sum(),
                lethal=(hp == 0).sum(),
                over=(raw > prev).sum(),
                mismatch=(np.minimum(raw, prev) != prev - hp).sum(),
                prior_loss=(prev < h[r[mask], -1, j[mask], 5]).sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "hitdepth.csv", index=False)


if __name__ == "__main__":
    main()
