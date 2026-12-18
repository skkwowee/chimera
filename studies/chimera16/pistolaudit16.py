"""One observation per regulation pistol round. Retrospective side-level outcomes only."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import GUNS, OUT, DemoParser, development, sources
from history16 import load_forecasts


def parse(job):
    path, key, rows = job
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    starts = bounds[[0, 12], 0]
    demo = DemoParser(str(path))
    hurt = demo.parse_event("player_hurt")
    hurt = hurt[(hurt.dmg_health > 0) & hurt.weapon.str.removeprefix("weapon_").isin(GUNS)]
    roster = demo.parse_ticks(["team_num", "health"], ticks=starts.tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    data = []
    for ix, k in rows:
        s, e = bounds[k - 1]
        at = roster[roster.tick == s]
        ids = pd.Index([str(uid) for side in (2, 3) for uid in sorted(at[at.team_num == side].steamid)])
        assert ids.is_unique and len(ids) == 10
        ev = hurt[(hurt.tick > s) & (hurt.tick <= e)]
        a = ids.get_indexer(ev.attacker_steamid.astype(str))
        b = ids.get_indexer(ev.user_steamid.astype(str))
        keep = (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        when = ev.tick.to_numpy()[keep] - s
        t = a[keep] < 5
        first_t = when[t].min(initial=99999)
        first_ct = when[~t].min(initial=99999)
        first = min(first_ct, first_t)
        data.append(
            (
                ix,
                first_t < first_ct,
                first_ct < first_t,
                first / 64 if first < 99999 else np.nan,
                abs(first_t - first_ct) <= 64 and first < 99999,
            )
        )
    return data


def main():
    d, _, _, _ = development()
    n = len(load_forecasts()[0])
    f = d[d["round"].isin([1, 13])].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    groups = {
        name: list(zip(g.index, g["round"], strict=True)) for name, g in f.groupby(f.series.astype(str) + "/" + f.demo)
    }
    jobs = [(path, name.replace("/", "_"), groups[name]) for path, name in sources() if name in groups]
    with ProcessPoolExecutor(max_workers=3) as pool:
        out = [a for batch in pool.map(parse, jobs) for a in batch]
    p = pd.DataFrame(out, columns=["ix", "t_first", "ct_first", "seconds", "both_hit_1s"]).set_index("ix")
    assert p.index.is_unique and set(p.index) == set(f.index)
    z = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[p.index, 1]
    for side, idx in [("t", slice(0, 5)), ("ct", slice(5, 10))]:
        a = z[:, idx]
        p[side + "_armor"] = (a[:, :, 1] > 0).sum(1)
        p[side + "_utility"] = a[:, :, 7:12].sum((1, 2))
        p[side + "_smokes"] = a[:, :, 7].sum(1)
        p[side + "_flash"] = a[:, :, 8].sum(1)
        p[side + "_gear"] = a[:, :, 2].sum(1)
    p["kits"] = z[:, 5:, 5].sum(1)
    p["win"] = d.win
    rows = []
    for group, flag in [("scored", p.index < n), ("extra", p.index >= n)]:
        for key, mask in dict(
            all=flag,
            first=d.loc[p.index, "round"] == 1,
            second=d.loc[p.index, "round"] == 13,
            t_hit=p.t_first,
            ct_hit=p.ct_first,
            t_armor_edge=p.t_armor > p.ct_armor,
            ct_armor_edge=p.t_armor < p.ct_armor,
            even=p.t_armor == p.ct_armor,
        ).items():
            a = p[flag & mask]
            if len(a):
                rows.append(
                    dict(
                        group=group,
                        scope=key,
                        rounds=len(a),
                        series=d.loc[a.index, "series"].nunique(),
                        **a.mean().to_dict(),
                    )
                )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "pistolaudit.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
