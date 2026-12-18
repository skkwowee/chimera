"""HE projectile registration and cutoff availability, first five distinct development maps.

No trajectory data retained. Throw and already-detonated filters operate
on event prefixes only. Later detonation locations are validation only.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chimera15"))
from objectives15 import DemoParser, sources

ROOT = Path("outputs/chimera16")


def audit(path, key, rows):
    parser = DemoParser(str(path))
    bounds = np.load(ROOT / "smokecenters_local" / f"{key}.npz")["rounds"]
    cuts = bounds[rows["round"].to_numpy() - 1, 0] + 64 * rows.seconds.to_numpy()
    raw = parser.parse_grenades()
    p = raw[raw.grenade_type == "CHEGrenadeProjectile"].copy()
    del raw
    names = ["grenade_thrown", "hegrenade_detonate", "weapon_fire"]
    ev = dict(parser.parse_events(names))
    launch = ev["grenade_thrown"]
    launch = launch[launch.weapon == "hegrenade"].drop_duplicates(["tick", "user_steamid"])
    fire = ev["weapon_fire"]
    fire = fire[fire.weapon.str.removeprefix("weapon_") == "hegrenade"]
    triggers = set(zip(fire.tick, fire.user_steamid.astype(str), strict=True))
    boom = ev["hegrenade_detonate"]
    blasts = {(e.entityid, str(e.user_steamid)): [] for e in boom.itertuples()}
    for e in boom.itertuples():
        blasts[e.entityid, str(e.user_steamid)].append(e)
    indexed = {}
    for (eid, owner), g in p.groupby(["grenade_entity_id", "steamid"]):
        for t in g.tick:
            indexed.setdefault((t, str(owner)), []).append(eid)
    duplicate = p.duplicated(["tick", "grenade_entity_id"]).sum()
    p = p.drop_duplicates(["tick", "grenade_entity_id"], keep="last")
    tracks = {
        (eid, str(owner)): g.set_index("tick")[["x", "y", "z"]].sort_index()
        for (eid, owner), g in p.groupby(["grenade_entity_id", "steamid"])
    }
    caught = []
    ages = []
    error = []
    used = set()
    new_only = 0
    links = trigger = with_lag = lingering = drawn = 0
    for e in launch.itertuples():
        owner = str(e.user_steamid)
        t = e.tick
        ids = indexed.get((t, owner), [])
        new_only += int(len(set(ids) - set(indexed.get((t - 1, owner), []))) == 1)
        trigger += int((t - 7, owner) in triggers)
        if len(ids) != 1:
            continue
        links += 1
        k = ids[0], owner
        track = tracks[k]
        start, end = bounds[np.searchsorted(bounds[:, 0], t, side="right") - 1]
        if not start <= t < end:
            continue
        for now in cuts[(cuts >= t) & (cuts < end)]:
            if now not in track.index or any(t <= b.tick <= now for b in blasts.get(k, [])):
                continue
            if not np.isfinite(track.loc[now]).all():
                continue
            caught.append(now)
            used.add((now, ids[0]))
            with_lag += int(now > t and now - 1 in track.index)
        # Diagnostics below may inspect future rows. Never use these to select eligible cuts.
        later = [b for b in blasts.get(k, []) if t < b.tick < end]
        if later:
            b = min(later, key=lambda a: a.tick)
            ages.append(b.tick - t)
            lingering += int(b.tick + 8 in track.index)
            if b.tick - 1 in track.index:
                drawn += 1
                error.append(np.linalg.norm(track.loc[b.tick - 1].to_numpy() - [b.x, b.y, b.z]))
    visible = p[p.tick.isin(cuts)]
    return dict(
        map=rows["map"].iloc[0],
        windows=len(rows),
        launches=len(launch),
        same_tick_unique=links,
        new_only=new_only,
        fire_minus7=trigger,
        duplicates=duplicate,
        null_xyz=p[["x", "y", "z"]].isna().any(axis=1).sum(),
        matched_detonations=len(ages),
        age104=np.sum(np.array(ages) == 104),
        remain8=lingering,
        previous=drawn,
        previous_error_median=np.median(error),
        previous_error_max=max(error, default=np.nan),
        raw_at_cut=len(visible),
        raw_windows=visible.tick.nunique(),
        active_at_cut=len(used),
        active_windows=len(set(caught)),
        prior_velocity=with_lag,
    )


def main():
    d = pd.read_csv(ROOT.parent / "chimera12/rows.csv")
    demo = d.series.astype(str) + "/" + d.demo
    maps = set()
    report = []
    for path, name in sources():
        rows = d[demo == name]
        if rows.empty or rows["map"].iloc[0] in maps:
            continue
        maps.add(rows["map"].iloc[0])
        report.append(audit(path, name.replace("/", "_"), rows))
        if len(maps) == 5:
            break
    result = pd.DataFrame(report)
    result.to_csv(ROOT / "flightprobe.csv", index=False)
    print(result.round(3).to_string(index=False))
    print(result.sum(numeric_only=True).to_string())


if __name__ == "__main__":
    main()
