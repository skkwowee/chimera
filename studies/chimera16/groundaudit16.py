"""Is the dropper origin close to the eventual C4 collector?

Compare event player positions, not C4 entity positions. Link only within
the round before another drop or plant. Measure the last CT killer of a T
at drop (within 5s) and, if alive, at recovery. Use the dropper's own
killer on a death drop. All positions and timings are retrospective.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from objectives15 import DemoParser, sources


def xyz(e, who="user"):
    return np.array([getattr(e, who + "_" + k) for k in "XYZ"], float)


def extract(path, key):
    ticks = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    parser = DemoParser(str(path))
    names = ["bomb_dropped", "bomb_pickup", "player_death", "bomb_planted", "item_pickup"]
    ev = dict(parser.parse_events(names, player=["X", "Y", "Z", "team_num"]))
    # Only request current positions on drop and recovery ticks.
    sample = sorted(set(ev["bomb_dropped"].tick) | set(ev["bomb_pickup"].tick))
    poses = parser.parse_ticks(["X", "Y", "Z", "health"], ticks=sample)
    locations = {
        (e.tick, int(e.steamid)): np.array([e.X, e.Y, e.Z])
        for e in poses.itertuples()
        if e.health > 0 and pd.notna(e.steamid)
    }

    def in_round(name, start, end):
        if name not in ev:
            return []
        tab = ev[name]
        return list(tab[(tab.tick >= start) & (tab.tick < end)].sort_values("tick").itertuples())

    rows = []
    for rid, (start, end) in enumerate(ticks):
        drops, picks, deaths, plants, items = [in_round(name, start, end) for name in names]
        for a in drops:
            t = a.tick
            if a.user_team_num != 2 or pd.isna(a.user_steamid):
                continue
            boundary = min([end] + [b.tick for b in drops + plants if b.tick > t])
            options = [b for b in picks if t < b.tick < boundary and b.user_team_num == 2]
            matched = [b for b in deaths if b.user_steamid == a.user_steamid and b.tick == t]
            prior = matched or [
                b for b in deaths if b.user_team_num == 2 and b.attacker_team_num == 3 and 0 <= t - b.tick <= 320
            ]
            killer = None
            if prior and prior[-1].attacker_team_num == 3 and pd.notna(prior[-1].attacker_steamid):
                killer = int(prior[-1].attacker_steamid)
            drop = xyz(a)
            loc = locations.get((t, killer), np.full(3, np.nan))
            row = dict(
                demo=key,
                rid=rid,
                death=bool(matched),
                xyz=np.isfinite(drop).all(),
                late=t > start + 640,
                same_tick=any(b.tick == t for b in picks),
                pickup=bool(options),
                remaining=(end - t) / 64,
                killer_dist=np.linalg.norm(drop - loc),
                death_gap=np.linalg.norm(drop - xyz(matched[0])) if matched else np.nan,
                seconds=np.nan,
                dist=np.nan,
                z=np.nan,
                self_pick=False,
                verified=False,
                killer_pick=np.nan,
                killer_fixed=np.nan,
            )
            if options:
                b = options[0]
                pickup = xyz(b)
                row.update(
                    seconds=(b.tick - t) / 64,
                    dist=np.linalg.norm(drop - pickup),
                    z=abs(drop[2] - pickup[2]),
                    self_pick=b.user_steamid == a.user_steamid,
                    verified=any(
                        c.item == "c4" and c.tick == b.tick and c.user_steamid == b.user_steamid for c in items
                    ),
                    killer_pick=np.linalg.norm(pickup - locations.get((b.tick, killer), np.full(3, np.nan))),
                    killer_fixed=np.linalg.norm(pickup - loc),
                )
            rows.append(row)
    return rows


def main():
    d = load_forecasts()[0]
    expected = set(d.series.astype(str) + "/" + d.demo)
    done = set()
    rows = []
    for path, name in sources():
        if name not in expected:
            continue
        assert name not in done
        done.add(name)
        rows.extend(extract(path, name.replace("/", "_")))
        if len(done) % 10 == 0:
            print(len(done), len(expected), flush=True)
    assert done == expected
    f = pd.DataFrame(rows)
    stats = []
    for label, mask in dict(
        all=f.death.notna(),
        late=f.late,
        fast=f.seconds <= 2,
        slow=f.seconds > 2,
        near=f.killer_dist <= 500,
        far=f.killer_dist > 500,
        other=f.pickup & ~f.self_pick,
    ).items():
        for death, g in f[mask].groupby("death"):
            distances = g.dist.dropna()
            sec = g.seconds.dropna()
            k = g.killer_pick.dropna()
            stats.append(
                dict(
                    scope=label,
                    death=death,
                    demos=g.demo.nunique(),
                    rounds=len(g[["demo", "rid"]].drop_duplicates()),
                    drops=len(g),
                    valid=g.xyz.sum(),
                    same_tick=g.same_tick.sum(),
                    recoveries=g.pickup.sum(),
                    confirmed=g.verified.sum(),
                    same_player=g.self_pick.sum(),
                    max_death_gap=g.death_gap.max(),
                    pairs=len(distances),
                    median=distances.median(),
                    p90=distances.quantile(0.90),
                    p95=distances.quantile(0.95),
                    within100=(distances <= 100).mean(),
                    within200=(distances <= 200).mean(),
                    vertical64=(g.z.dropna() > 64).mean(),
                    seconds=sec.median(),
                    seconds90=sec.quantile(0.90),
                    under2=(sec <= 2).sum(),
                    under5=(sec <= 5).sum(),
                    killer_known=g.killer_dist.count(),
                    killer_near_drop=(g.killer_dist <= 500).sum(),
                    killer_at_drop=g.killer_dist.median(),
                    killer_alive=len(k),
                    near_pickup=(k <= 500).sum(),
                    killer_at_pickup=k.median(),
                    fixed_at_pickup=g.killer_fixed.median(),
                )
            )
    tab = pd.DataFrame(stats)
    tab.to_csv(OUT / "groundaudit.csv", index=False)
    print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
