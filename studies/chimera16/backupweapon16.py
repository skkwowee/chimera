"""Replay labels only for preselected coachbackup injury alerts.
Prior damage covers (−1s,0], future opposing contacts (0,5s].
Same weapon means the recorded weapon name, not the same physical item.
Shared contact allows either damage direction for both players.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from coachbackup16 import signals
from fireclock16 import GUNS, OUT, DemoParser, development, sources
from history16 import load_forecasts


def parse(job):
    path, key, rows = job
    demo = DemoParser(str(path))
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    hur = demo.parse_event("player_hurt")
    hur = hur[hur.dmg_health > 0]
    roster = demo.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[roster.team_num.isin([2, 3]) & (roster.health > 0)]
    records = []
    for k, part in rows.groupby("round"):
        s, e = bounds[k - 1]
        ids = pd.Index(roster[roster.tick == s].sort_values(["team_num", "steamid"]).steamid.astype(str))
        assert len(ids) == 10 and ids.is_unique
        g = hur[(hur.tick > s) & (hur.tick <= e)]
        a = ids.get_indexer(g.attacker_steamid.astype(str))
        b = ids.get_indexer(g.user_steamid.astype(str))
        valid = (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        weapon = g.weapon.str.removeprefix("weapon_")
        gun = weapon.isin(GUNS).to_numpy()
        utility = weapon.isin(["hegrenade", "inferno", "molotov", "incgrenade"]).to_numpy()
        w = weapon.fillna("?").to_numpy()
        for row in part.itertuples():
            i, j = row.slot, row.mate
            dt = g.tick.to_numpy() - s - 64 * row.seconds
            old = valid & (b == j) & (dt > -64) & (dt <= 0)
            future = valid & (dt > 0) & (dt <= 320)
            own = future & ((a == i) | (b == i))
            other = future & ((a == j) | (b == j))
            enemy = np.where(a // 5 == i // 5, b, a)
            same = own & np.isin(enemy, a[old])
            repeated = own & (b == i) & np.isin(a, a[old])
            identical = any(((a == a[l]) & (w == w[l]) & repeated).any() for l in np.flatnonzero(old))
            shared = own & np.isin(enemy, enemy[other])
            together = own & gun & np.isin(enemy, enemy[other & gun])
            direct = own & gun & np.isin(enemy, a[old & gun])
            give = dt[direct & (a == i)].min(initial=999)
            take = dt[direct & (b == i)].min(initial=999)
            records.append(
                dict(
                    split=row.split,
                    prior_gun=(old & gun).any(),
                    prior_util=(old & utility).any(),
                    prior_any=old.any(),
                    contact=own.any(),
                    gun_contact=(own & gun).any(),
                    utility_only=own.any() and not (own & ~utility).any(),
                    shared=shared.any(),
                    shared_guns=together.any(),
                    both_shoot=(own & gun & (a == i) & np.isin(enemy, enemy[other & gun & (a == j)])).any(),
                    same_prior=same.any(),
                    same_guns=direct.any(),
                    gun_out=give < take,
                    gun_in=take < give,
                    gun_tie=give == take < 999,
                    same_guns_shared=(direct & together).any(),
                    repeated=repeated.any(),
                    same_weapon=identical,
                    changed_weapon=repeated.any() and not identical,
                    gun_lag=dt[own & gun].min(initial=999),
                )
            )
    return records


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, rules = signals(h)
    df = (
        d.iloc[r][["series", "demo", "round", "seconds"]]
        .reset_index(drop=True)
        .assign(slot=i, mate=j, split=np.where(r < n, "scored", "extra"))
    )
    alert = df[rules["injury"]].sort_values("seconds").drop_duplicates(["series", "demo", "round", "slot"])
    groups = dict(tuple(alert.groupby(alert.series.astype(str) + "/" + alert.demo)))
    jobs = [(path, name.replace("/", "_"), groups[name]) for path, name in sources() if name in groups]
    assert len(jobs) == len(groups)
    with ProcessPoolExecutor(max_workers=2) as pool:
        z = pd.DataFrame([a for batch in pool.map(parse, jobs) for a in batch])
    rows = []
    for group, v in z.groupby("split"):
        assert (len(v), v.contact.sum(), v.shared.sum()) == ((445, 192, 115) if group == "scored" else (604, 253, 154))
        for key, q in dict(
            all=v.prior_any | ~v.prior_any,
            gun=v.prior_gun & ~v.prior_util,
            utility=v.prior_util & ~v.prior_gun,
            mixed=v.prior_gun & v.prior_util,
            other=v.prior_any & ~v.prior_gun & ~v.prior_util,
            unknown=~v.prior_any,
        ).items():
            f = v[q]
            hit = f.gun_lag < 999
            rows.append(
                dict(
                    split=group,
                    prior=key,
                    alerts=len(f),
                    **f.drop(columns=["split", "gun_lag"]).sum().to_dict(),
                    lead_1s=(hit & (f.gun_lag >= 64)).sum(),
                    median_seconds=f.gun_lag[hit].median() / 64,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "backupweapon.csv", index=False)


if __name__ == "__main__":
    main()
