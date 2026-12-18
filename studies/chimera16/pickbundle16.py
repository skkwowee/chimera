"""Same-player item bundles and coincident non-step sounds in development.

An isolated pickup means no other distinct item for the player on that tick.
Sound coincidence is not a listener receipt. Motion uses the event snapshot.
No future labels or scored predictions are used.
"""

import numpy as np
import pandas as pd
from replyitems16 import OUT, PRIMARY, DemoParser, sources

UTILITY = {"smokegrenade", "flashbang", "hegrenade", "incgrenade", "molotov", "decoy"}
PISTOLS = {"glock", "usp_silencer", "hkp2000", "p250", "elite", "fiveseven", "tec9", "deagle", "cz75a", "revolver"}


def family(item):
    if item in UTILITY:
        return "utility"
    if item in PRIMARY:
        return "primary"
    if item in PISTOLS:
        return "pistol"
    return item


def collect(path, key):
    ticks = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    fields = ["is_walking", "velocity_X", "velocity_Y", "duck_amount"]
    events = dict(DemoParser(str(path)).parse_events(["item_pickup", "player_sound"], player=fields))
    keys = ["tick", "user_steamid"]
    p = events["item_pickup"].drop_duplicates(keys + ["item"])
    rid = np.searchsorted(ticks[:, 0], p.tick.to_numpy()) - 1
    p = p[(rid >= 0) & (p.tick > ticks[rid, 0] + 640) & (p.tick < ticks[rid, 1])].copy()
    assert p[keys + ["item", "silent"]].notna().all().all()
    sounds = events["player_sound"]
    sounds = sounds[~sounds.step & sounds.user_steamid.notna()]
    lookup = {}
    for t, user, rad in sounds[keys + ["radius"]].itertuples(index=False, name=None):
        lookup.setdefault((t, user), set()).add(int(rad))
    rows = []
    for (tick, user), group in p.groupby(keys, sort=False):
        first = group.iloc[0]
        speed = np.hypot(first.user_velocity_X, first.user_velocity_Y)
        if first[[f"user_{k}" for k in fields]].isna().any():
            motion = "unknown"
        elif speed < 10:
            motion = "still"
        elif first.user_duck_amount > 0.5:
            motion = "crouch"
        elif first.user_is_walking:
            motion = "walk"
        elif speed >= 140:
            motion = "run"
        else:
            motion = "other"
        radii = lookup.get((tick, user), set())
        items = sorted(group.item.tolist())
        kinds = sorted(family(item) for item in items)
        rows.append(
            dict(
                items="+".join(items),
                bundle="+".join(kinds),
                count=len(items),
                silent="mixed" if group.silent.nunique() > 1 else str(int(first.silent)),
                motion=motion,
                radius="+".join(map(str, sorted(radii))) or "none",
                demo=key,
                speed=speed,
                sound=int(bool(radii)),
                previous=int((tick - 1, user) in lookup),
                following=int((tick + 1, user) in lookup),
                walking=int(bool(first.user_is_walking)) if pd.notna(first.user_is_walking) else 0,
            )
        )
    return rows


def main():
    d = pd.read_csv(OUT.parent / "chimera12/rows.csv")
    names = set(d.series.astype(str) + "/" + d.demo)
    done = set()
    rows = []
    for path, name in sources():
        if name not in names:
            continue
        assert name not in done
        rows.extend(collect(path, name.replace("/", "_")))
        done.add(name)
        print(len(done), len(names), len(rows), flush=True)
    assert done == names
    data = pd.DataFrame(rows)
    totals = pd.read_csv(OUT / "replyitems.csv")
    assert data["count"].sum() == totals.late.sum()
    keys = ["items", "bundle", "count", "silent", "motion", "radius"]
    table = data.groupby(keys).agg(
        events=("demo", "size"),
        demos=("demo", "nunique"),
        mean_speed=("speed", "mean"),
        walking=("walking", "sum"),
        sound=("sound", "sum"),
        previous=("previous", "sum"),
        following=("following", "sum"),
    )
    assert table.events.sum() == len(rows)
    table.reset_index().to_csv(OUT / "pickbundle.csv", index=False)
    print(data.groupby("bundle").size().sort_values(ascending=False).head(25))
    solo = data[data["count"] == 1]
    print(pd.crosstab([solo.bundle, solo.motion], solo.radius).to_string())


if __name__ == "__main__":
    main()
