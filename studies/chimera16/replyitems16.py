"""Coverage of item events in development demos. No instance ID on pickups.

Restrict live pickups to post-freeze and before round end. Deduplicate
tick/player/item, exclude the first ten seconds in late counts. Classify
nearby recent deaths as potential sources only, not proven transfers.
"""

import re

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from objectives15 import DemoParser, sources

EVENTS = ["item_pickup", "item_remove", "item_equip", "weapon_drop"]
PRIMARY = set(
    [
        "ak47",
        "aug",
        "awp",
        "bizon",
        "famas",
        "g3sg1",
        "galilar",
        "m249",
        "m4a1",
        "m4a1_silencer",
        "mac10",
        "mag7",
        "mp5sd",
        "mp7",
        "mp9",
        "negev",
        "nova",
        "p90",
        "sawedoff",
        "scar20",
        "sg556",
        "ssg08",
        "ump45",
        "xm1014",
    ]
)
ALIASES = {
    "m4a4": "m4a1",
    "m4a1s": "m4a1",
    "m4a1silencer": "m4a1",
    "galilar": "galilar",
    "sg553": "sg556",
    "ppbizon": "bizon",
}


def canon(item):
    s = re.sub("[^a-z0-9]", "", str(item).lower())
    return ALIASES.get(s, s)


def extract(path, key):
    ticks = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    ev = dict(
        DemoParser(str(path)).parse_events(
            EVENTS + ["player_death"], player=["X", "Y", "Z", "team_num", "inventory", "active_weapon_name"]
        )
    )
    out = dict(demos=1, rounds=len(ticks))

    def timed(t):
        idx = np.searchsorted(ticks[:, 0], t) - 1
        return idx, (idx >= 0) & (t < ticks[idx, 1])

    for name in EVENTS:
        table = ev.get(name, pd.DataFrame())
        out[name] = len(table)
        out[name + "_demos"] = int(len(table) > 0)
        out[name + "_live"] = timed(table.tick.to_numpy())[1].sum() if len(table) else 0
    cols = [
        "unique",
        "late",
        "late_primary",
        "late_utility",
        "late_defuser",
        "late_c4",
        "late_primary_silent",
        "primary_demos",
        "primary_rounds",
        "near_death",
        "near_match",
        "near_match_friendly",
        "near_match_enemy",
        "near_match_unique",
        "near_match_active",
        "near_match_2s",
    ]
    out.update(dict.fromkeys(cols, 0))
    if not out["item_pickup"]:
        return out
    p = ev["item_pickup"].drop_duplicates(["tick", "user_steamid", "item"]).copy()
    p["rid"], valid = timed(p.tick.to_numpy())
    out["unique"] = valid.sum()
    p = p[valid & (p.tick > ticks[p.rid, 0] + 640)]
    out["late"] = len(p)
    out["late_utility"] = p.item.isin(
        ["smokegrenade", "flashbang", "hegrenade", "incgrenade", "molotov", "decoy"]
    ).sum()
    out["late_defuser"] = (p.item == "defuser").sum()
    out["late_c4"] = (p.item == "c4").sum()
    p = p[p.item.isin(PRIMARY)]
    out.update(
        late_primary=len(p),
        late_primary_silent=p.silent.sum(),
        primary_demos=int(len(p) > 0),
        primary_rounds=p.rid.nunique(),
    )
    d = ev["player_death"].copy()
    d["rid"], valid = timed(d.tick.to_numpy())
    d = d[valid]
    for a in p.itertuples():
        candidates = []
        for b in d[(d.rid == a.rid) & (d.tick < a.tick) & (d.tick >= a.tick - 320)].itertuples():
            dist = np.linalg.norm(np.array([a.user_X - b.user_X, a.user_Y - b.user_Y, a.user_Z - b.user_Z]))
            if dist <= 175 and a.user_steamid != b.user_steamid:
                candidates.append(b)
        out["near_death"] += bool(candidates)
        matched = [
            b
            for b in candidates
            if isinstance(b.user_inventory, list) and canon(a.item) in {canon(z) for z in b.user_inventory}
        ]
        if matched:
            out["near_match"] += 1
            out["near_match_unique"] += len(matched) == 1
            b = min(matched, key=lambda b: a.tick - b.tick)
            out["near_match_friendly"] += a.user_team_num == b.user_team_num
            out["near_match_enemy"] += a.user_team_num != b.user_team_num
            out["near_match_active"] += canon(b.user_active_weapon_name) == canon(a.item)
            out["near_match_2s"] += a.tick - b.tick <= 128
    return out


def main():
    d = load_forecasts()[0]
    names = d.series.astype(str) + "/" + d.demo
    expected = set(names)
    seen = set()
    rows = []
    for path, name in sources():
        if name not in expected:
            continue
        assert name not in seen
        result = extract(path, name.replace("/", "_"))
        rows.append(dict(map=d.loc[names == name, "map"].iloc[0], **result))
        seen.add(name)
        if len(rows) % 10 == 0:
            print(len(rows), len(expected), pd.DataFrame(rows).late_primary.sum(), flush=True)
    assert seen == expected
    tab = pd.DataFrame(rows).groupby("map").sum()
    tab.to_csv(OUT / "replyitems.csv")
    print(tab.sum().to_string())


if __name__ == "__main__":
    main()
