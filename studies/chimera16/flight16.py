"""HE state available at each development cutoff, full dev and extra only.

The start is the first contiguous tick for the entity and owner, not
inferred from future detonation. Ignore lingering rows at age 104 and
later, and any already recorded detonation. Each owner's most recent
active projectile occupies their initial roster slot, even after death.
Channels: age+1 ticks, position XYZ, velocity XYZ in units/s. A new
projectile has no backward difference and gets zero velocity.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chimera15"))
from objectives15 import DemoParser, sources

OUT = Path("outputs/chimera16")


def extract(path, key, rows, hp):
    parser = DemoParser(str(path))
    bounds = np.load(OUT / "smokecenters_local" / f"{key}.npz")["rounds"]
    now = bounds[rows["round"].to_numpy() - 1, 0] + 64 * rows.seconds.to_numpy()
    assert len(np.unique(now)) == len(rows)
    raw = parser.parse_grenades()
    p = raw.loc[
        raw.grenade_type == "CHEGrenadeProjectile", ["tick", "grenade_entity_id", "steamid", "x", "y", "z"]
    ].copy()
    del raw
    p = p.drop_duplicates(["tick", "grenade_entity_id"], keep="last").sort_values(["grenade_entity_id", "tick"])
    start = (p.tick.diff() != 1) | (p.grenade_entity_id.diff() != 0) | (p.steamid != p.steamid.shift()).fillna(True)
    p["first"] = p.tick.where(start).ffill().astype(int)
    p["age"] = p.tick - p["first"]
    xyz = p[["x", "y", "z"]]
    p[["vx", "vy", "vz"]] = xyz.diff().mul(64).where(~start, 0.0)
    ev = dict(parser.parse_events(["grenade_thrown", "hegrenade_detonate"]))
    launches = ev.get("grenade_thrown")
    throws = set()
    if launches is not None and len(launches):
        throws = {(e.tick, str(e.user_steamid)) for e in launches.itertuples() if e.weapon == "hegrenade"}
    blast = {}
    for e in ev.get("hegrenade_detonate", pd.DataFrame()).itertuples():
        blast.setdefault(e.entityid, []).append(e.tick)
    roster = parser.parse_ticks(["team_num", "health"], ticks=np.unique(np.r_[bounds[:, 0], now]).tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    slots = {}
    for num, ix in rows.groupby("round").indices.items():
        launch = bounds[num - 1, 0]
        initial = roster.loc[launch]
        ids = [i for side in [2, 3] for i in sorted(initial.index[(initial.team_num == side) & (initial.health > 0)])]
        assert len(ids) == 10
        slots[num] = {str(i): j for j, i in enumerate(ids)}
        health = roster.health.reindex(pd.MultiIndex.from_product([now[ix], ids])).to_numpy().reshape(-1, 10)
        np.testing.assert_array_equal(health, hp[ix])
    index = {tick: i for i, tick in enumerate(now)}
    candidates = p[p.tick.isin(index)].sort_values("first")
    out = np.zeros((len(rows), 10, 7), "f")
    stats = dict(
        demos=1,
        throws=len(throws),
        no_throw=int(not throws),
        raw=len(candidates),
        expired=0,
        exploded=0,
        missing=0,
        overlap=0,
        at_throw=0,
        confirmed=0,
    )
    for e in candidates.itertuples():
        if e.age >= 104:
            stats["expired"] += 1
            continue
        if any(e.first <= t <= e.tick for t in blast.get(e.grenade_entity_id, [])):
            stats["exploded"] += 1
            continue
        r = index[e.tick]
        num = rows["round"].iloc[r]
        owner = str(e.steamid)
        j = slots[num].get(owner)
        values = np.array([e.age + 1, e.x, e.y, e.z, e.vx, e.vy, e.vz])
        if j is None or e.first < bounds[num - 1, 0] or not np.isfinite(values).all():
            stats["missing"] += 1
            continue
        stats["overlap"] += int(out[r, j, 0] > 0)
        stats["at_throw"] += int(e.age == 0)
        stats["confirmed"] += int((e.first, owner) in throws)
        out[r, j] = values
    return out, stats


def worker(args):
    path, key, rows, hp = args
    file = OUT / "flight_local" / f"{key}.npz"
    if not file.exists():
        data, stats = extract(path, key, rows, hp)
        np.savez(file, data=data, **stats)
    with np.load(file) as z:
        data = z["data"]
        stats = {k: int(z[k]) for k in z.files if k != "data"}
    # A frozen, already exploded entity can reappear after a gap in ticks.
    # Require launch evidence for every zero-velocity candidate, including
    # new entities without a previous position. Both events are historical.
    stats["unverified_static"] = 0
    check = (data[..., 0] > 0) & (data[..., 4:] == 0).all(2)
    if check.any():
        parser = DemoParser(str(path))
        bounds = np.load(OUT / "smokecenters_local" / f"{key}.npz")["rounds"]
        events = dict(parser.parse_events(["grenade_thrown", "weapon_fire"]))
        thrown = {
            (e.tick, str(e.user_steamid))
            for e in events.get("grenade_thrown", pd.DataFrame()).itertuples()
            if e.weapon == "hegrenade"
        }
        fired = {
            (e.tick, str(e.user_steamid))
            for e in events["weapon_fire"].itertuples()
            if e.weapon.removeprefix("weapon_") == "hegrenade"
        }
        roster = parser.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
        for r, j in zip(*np.where(check), strict=True):
            start = bounds[rows["round"].iloc[r] - 1, 0]
            sub = roster[(roster.tick == start) & (roster.health > 0)]
            owner = [str(i) for s in [2, 3] for i in sorted(sub[sub.team_num == s].steamid)][j]
            birth = start + 64 * rows.seconds.iloc[r] - int(data[r, j, 0]) + 1
            if (birth, owner) not in thrown and not any((birth - k, owner) in fired for k in range(17)):
                data[r, j] = 0
                stats["unverified_static"] += 1
    return rows.index.to_numpy(), data, stats


def diagnostic(args):
    """Future-only diagnostic. Strict 104-tick fuse, same owner, same round."""
    path, key, rows, _ = args
    age = np.load(OUT / "flight-local.npy", mmap_mode="r")[rows.index.to_numpy(), :, 0].astype(int)
    out = np.full((len(rows), 10, 3), np.nan, "f")
    if not age.any():
        return rows.index.to_numpy(), out
    parser = DemoParser(str(path))
    bounds = np.load(OUT / "smokecenters_local" / f"{key}.npz")["rounds"]
    roster = parser.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    events = parser.parse_event("hegrenade_detonate")
    positions = {(e.tick, str(e.user_steamid)): [e.x, e.y, e.z] for e in events.itertuples()}
    for k, ix in rows.groupby("round").indices.items():
        start, end = bounds[k - 1]
        sub = roster[roster.tick == start]
        ids = [str(p) for side in (2, 3) for p in sorted(sub[sub.team_num == side].steamid)]
        assert len(ids) == 10
        for r, j in zip(*np.where(age[ix] > 0), strict=True):
            i = ix[r]
            now = start + 64 * rows.seconds.iloc[i]
            det = now + 105 - age[i, j]
            assert det > now
            if det <= end and (det, ids[j]) in positions:
                out[i, j] = positions[det, ids[j]]
    return rows.index.to_numpy(), out


def truth(todo, n):
    result = np.full((n, 10, 3), np.nan, "f")
    with ProcessPoolExecutor(max_workers=4) as pool:
        for ix, xyz in pool.map(diagnostic, todo):
            result[ix] = xyz
    present = np.isfinite(result).all(2)
    active = np.load(OUT / "flight-local.npy", mmap_mode="r")[..., 0] > 0
    assert not (present & ~active).any()
    np.save(OUT / "flighttruth-local.npy", result)
    print("Known future detonations", present.sum(), "/", active.sum())


def main():
    base = OUT.parent / "chimera12"
    paths = [base, base / "extra"]
    frames = [pd.read_csv(path / "rows.csv") for path in paths]
    d = pd.concat(frames, ignore_index=True)
    hp = np.concatenate([np.load(path / "history.npy", mmap_mode="r")[:, -1, :, 5] for path in paths])
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    (OUT / "flight_local").mkdir(exist_ok=True)
    todo = [
        (path, name.replace("/", "_"), d.iloc[groups[name]], hp[groups[name]])
        for path, name in sources()
        if name in groups
    ]
    if "--truth" in sys.argv:
        truth(todo, len(d))
        return
    buf = np.zeros((len(d), 10, 7), "f")
    seen = np.zeros(len(d), bool)
    logs = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for num, (ix, data, stats) in enumerate(pool.map(worker, todo), 1):
            assert not seen[ix].any()
            seen[ix] = True
            buf[ix] = data
            logs.append(
                dict(
                    group="scored" if ix[0] < len(frames[0]) else "extra",
                    windows=len(ix),
                    active=(data[..., 0] > 0).sum(),
                    covered=(data[..., 0] > 0).any(1).sum(),
                    dead_owner=((data[..., 0] > 0) & (hp[ix] <= 0)).sum(),
                    **stats,
                )
            )
            if num % 5 == 0:
                print(num, len(todo), seen.sum(), flush=True)
    assert seen.all() and np.isfinite(buf).all()
    assert (buf[..., 0] <= 104).all() and not buf[buf[..., 0] == 0].any()
    np.save(OUT / "flight-local.npy", buf)
    summary = pd.DataFrame(logs).groupby("group").sum()
    summary.to_csv(OUT / "flight.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
