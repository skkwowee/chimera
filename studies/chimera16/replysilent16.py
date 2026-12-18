"""Do demo pickup silent flags correspond to same-player player_sound events?

Live pickups after ten seconds, plus all-live sensitivity. Compare +/-2 tick
matches with a five-tick window centered eight ticks earlier. A coincident
sound is not necessarily a pickup, and tells nothing about receipt.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from objectives15 import DemoParser, sources
from replyitems16 import PRIMARY


def extract(path, key):
    ticks = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    events = dict(
        DemoParser(str(path)).parse_events(
            ["item_pickup", "player_sound"], player=["velocity_X", "velocity_Y", "duck_amount"]
        )
    )
    p = events["item_pickup"].drop_duplicates(["tick", "user_steamid", "item"]).copy()
    rid = np.searchsorted(ticks[:, 0], p.tick) - 1
    p["age"] = p.tick - ticks[rid, 0]
    p = p[(rid >= 0) & (p.tick < ticks[rid, 1])].copy()
    p["primary"] = p.item.isin(PRIMARY)
    p["kind"] = np.select(
        [
            p.primary,
            p.item.isin(["smokegrenade", "flashbang", "hegrenade", "incgrenade", "molotov", "decoy"]),
            p.item == "c4",
            p.item == "defuser",
        ],
        ["primary", "utility", "c4", "kit"],
        default="other",
    )
    p["solo"] = ~p.duplicated(["tick", "user_steamid"], keep=False)
    p["speed"] = np.hypot(p.user_velocity_X, p.user_velocity_Y)
    p["crouch"] = p.user_duck_amount >= 0.5
    p["motion"] = np.select(
        [p.crouch, p.speed < 10, p.speed < 140, p.speed >= 140], ["crouch", "still", "slow", "fast"], default="missing"
    )
    p["demo"] = key
    sound = events.get("player_sound", pd.DataFrame())
    p["available"] = len(sound) > 0
    assert not p.user_steamid.isna().any()
    for name, step in [("step", True), ("nonstep", False)]:
        for mode in ["exact", "near", "prior"]:
            p[name + "_" + mode] = False
        if sound.empty:
            continue
        sounds = sound[(sound.step == step) & (sound.radius > 0)]
        for uid, seq in sounds.groupby("user_steamid"):
            mask = p.user_steamid == uid
            t = p.loc[mask, "tick"].to_numpy()
            ts = np.sort(seq.tick.to_numpy())
            for mode, lo, hi in [("exact", 0, 0), ("near", -2, 2), ("prior", -10, -6)]:
                p.loc[mask, name + "_" + mode] = np.searchsorted(ts, t + hi, side="right") > np.searchsorted(ts, t + lo)
    p["either"] = p.step_near | p.nonstep_near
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
        pieces.append(extract(path, name.replace("/", "_")))
        seen.add(name)
        if len(seen) % 10 == 0:
            print(len(seen), len(names), flush=True)
    assert names == seen
    f = pd.concat(pieces, ignore_index=True)
    print("demos by availability", f.groupby("available").demo.nunique())
    late = f[f.age > 640]
    reports = []
    for scope, frame in [("live", f), ("late", late), ("solo", late[late.solo])]:
        for parts in [[], ["kind"], ["motion"], ["kind", "motion"]]:
            for _, group in frame.groupby(["available", "silent", *parts]):
                row = dict(
                    scope=scope,
                    demos=group.demo.nunique(),
                    available=group.available.iloc[0],
                    silent=group.silent.iloc[0],
                    kind=group.kind.iloc[0] if "kind" in parts else "all",
                    motion=group.motion.iloc[0] if "motion" in parts else "all",
                    pickups=len(group),
                    speed=group.speed.mean(),
                    crouch=group.crouch.mean(),
                    missing_speed=group.speed.isna().sum(),
                )
                for col in [
                    "step_exact",
                    "step_near",
                    "step_prior",
                    "nonstep_exact",
                    "nonstep_near",
                    "nonstep_prior",
                    "either",
                ]:
                    row[col] = group[col].mean() if row["available"] else np.nan
                reports.append(row)
    result = pd.DataFrame(reports)
    result.to_csv(OUT / "replysilent.csv", index=False)
    print(
        result[(result.scope == "late") & ((result.kind == "all") | (result.motion == "all"))]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
