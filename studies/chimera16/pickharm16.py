"""Enemy HP damage around live C4 and grenade pickups after ten seconds.

Count item events. Same-tick combat excluded from both sides of the
comparison and included in exclusions. No recent death means anywhere in
the preceding three seconds. Recent damage concerns the picker in either
direction. Conditioning on clean history forces pre-rates to zero.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from objectives15 import DemoParser, sources


def extract(path, key):
    rounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    events = dict(
        DemoParser(str(path)).parse_events(
            ["item_pickup", "player_death", "player_hurt"], player=["team_num", "velocity_X", "velocity_Y"]
        )
    )
    p = events["item_pickup"].drop_duplicates(["tick", "user_steamid", "item"]).copy()
    p["solo"] = ~p.duplicated(["tick", "user_steamid"], keep=False)
    rid = np.searchsorted(rounds[:, 0], p.tick) - 1
    p["remain"] = rounds[rid, 1] - p.tick
    kinds = ["c4", "smokegrenade", "flashbang", "hegrenade", "incgrenade", "molotov", "decoy"]
    p = p[(rid >= 0) & (p.tick > rounds[rid, 0] + 640) & (p.remain > 0) & p.item.isin(kinds)].copy()
    p["kind"] = np.where(p.item == "c4", "c4", "utility")
    p["demo"] = key
    p["speed"] = np.hypot(p.user_velocity_X, p.user_velocity_Y)
    p["side"] = p.user_team_num
    t = p.tick.to_numpy()[:, None]
    uid = p.user_steamid.to_numpy()[:, None]
    death = events["player_death"].tick.to_numpy() - t
    p["no_death"] = ~((death >= -192) & (death <= 0)).any(1)
    hurt = events["player_hurt"]
    h = hurt[
        (hurt.dmg_health > 0)
        & hurt.attacker_team_num.isin([2, 3])
        & hurt.user_team_num.isin([2, 3])
        & (hurt.attacker_team_num != hurt.user_team_num)
    ]
    delay = h.tick.to_numpy() - t
    received = h.user_steamid.to_numpy() == uid
    dealt = h.attacker_steamid.to_numpy() == uid
    p["no_hit"] = ~(((delay >= -192) & (delay <= 0)) & (received | dealt)).any(1)
    p["same_tick"] = ((delay == 0) & (received | dealt)).any(1)
    p["clean"] = p.no_hit & p.no_death
    p["clean_solo"] = p.clean & p.solo
    for sec in (1, 3):
        for sign, kind in [(1, "post"), (-1, "pre")]:
            valid = (sign * delay > 0) & (sign * delay <= 64 * sec) & (delay <= p.remain.to_numpy()[:, None])
            for actor, name in [(received, "in"), (dealt, "out")]:
                p[f"{kind}_{name}_{sec}"] = (valid & actor).any(1)
    return p.drop(columns=["user_steamid", "user_name"])


def main():
    dev = load_forecasts()[0]
    names = set(dev.series.astype(str) + "/" + dev.demo)
    seen = set()
    pieces = []
    for path, name in sources():
        if name not in names:
            continue
        assert name not in seen
        seen.add(name)
        pieces.append(extract(path, name.replace("/", "_")))
        if len(seen) % 10 == 0:
            print(len(seen), len(names), flush=True)
    assert names == seen
    frame = pd.concat(pieces, ignore_index=True)
    assert frame.kind.value_counts().to_dict() == dict(c4=804, utility=2490)
    rows = []
    for sec in (1, 3):
        for scope, flag in dict(
            all=frame.remain > 0,
            no_death=frame.no_death,
            no_hit=frame.no_hit,
            clean=frame.clean,
            clean_solo=frame.clean_solo,
            complete=frame.remain >= 64 * sec,
            clean_complete=frame.clean & (frame.remain >= 64 * sec),
        ).items():
            for (kind, silent), g in frame[flag].groupby(["kind", "silent"]):
                row = dict(
                    seconds=sec,
                    scope=scope,
                    kind=kind,
                    silent=silent,
                    demos=g.demo.nunique(),
                    pickups=len(g),
                    speed=g.speed.mean(),
                    same_tick=g.same_tick.sum(),
                    complete=(g.remain >= 64 * sec).sum(),
                )
                for direction in ["in", "out"]:
                    for period in ["pre", "post"]:
                        label = period + "_" + direction
                        value = g[f"{label}_{sec}"]
                        row[label] = value.sum()
                        row[label + "_rate"] = value.mean()
                    row[direction + "_change"] = row["post_" + direction + "_rate"] - row["pre_" + direction + "_rate"]
                rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "pickharm.csv", index=False)
    print(result[result.scope.isin(["all", "no_death", "clean"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
