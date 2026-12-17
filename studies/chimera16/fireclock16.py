"""Count historical firearm discharge events, retaining shots before a player's death.

Counts bins oldest to newest, 32 ticks each. Age is the last event's lag
in ticks [0, 127], or -1 if absent. Shotgun pellets do not count separately.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development

# isort: split
from eventclock15 import rounds
from objectives15 import DemoParser, sources

GUNS = set(
    [
        "ak47",
        "aug",
        "awp",
        "bizon",
        "cz75a",
        "deagle",
        "elite",
        "famas",
        "fiveseven",
        "g3sg1",
        "galilar",
        "glock",
        "hkp2000",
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
        "p250",
        "p90",
        "revolver",
        "sawedoff",
        "scar20",
        "sg556",
        "ssg08",
        "tec9",
        "ump45",
        "usp_silencer",
        "xm1014",
    ]
)
SKIP = set(["flashbang", "smokegrenade", "hegrenade", "molotov", "incgrenade", "decoy", "taser", "c4", "bayonet"])


def aggregate(now, ticks, slots):
    counts = np.zeros((len(now), 4, 10), np.int16)
    age = np.full((len(now), 10), -1, np.int16)
    lag = now[:, None] - ticks[None, :]
    row, ev = np.where((lag >= 0) & (lag < 128))
    delta = lag[row, ev]
    np.add.at(counts, (row, 3 - delta // 32, slots[ev]), 1)
    np.maximum.at(age, (row, slots[ev]), 127 - delta)
    seen = age >= 0
    age[seen] = 127 - age[seen]
    assert counts.sum() == len(row)
    return counts, age


def extract(path, rows, h):
    demo = DemoParser(str(path))
    pairs = rounds(demo)
    start = np.array([s for s, _ in pairs])
    now = start[rows["round"].to_numpy() - 1] + 64 * rows.seconds.to_numpy()
    roster = demo.parse_ticks(["team_num", "health"], ticks=np.unique(np.r_[start, now]).tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    shots = demo.parse_event("weapon_fire")
    names = shots.weapon.str.removeprefix("weapon_")
    unknown = sorted(v for v in set(names.dropna()) - GUNS - SKIP if not v.startswith("knife"))
    shots = shots[names.isin(GUNS)]
    counts = np.zeros((len(rows), 4, 10), np.int16)
    age = np.full((len(rows), 10), -1, np.int16)
    for k, ix in rows.groupby("round").indices.items():
        s, e = pairs[k - 1]
        first = roster.loc[s]
        ids = [sorted(first.index[(first.team_num == team) & (first.health > 0)]) for team in (2, 3)]
        assert list(map(len, ids)) == [5, 5]
        order = ids[0] + ids[1]
        health = roster.health.reindex(pd.MultiIndex.from_product([now[ix], order])).to_numpy().reshape(-1, 10)
        np.testing.assert_array_equal(health, h[ix, -1, :, 5])
        ev = shots[(shots.tick >= s) & (shots.tick <= e)]
        lookup = {int(user): j for j, user in enumerate(order)}
        slots = ev.user_steamid.map(
            lambda user, lookup=lookup: lookup.get(int(user), -1) if pd.notna(user) else -1
        ).to_numpy(dtype=int)
        assert (slots >= 0).all()
        counts[ix], age[ix] = aggregate(now[ix], ev.tick.to_numpy(dtype=int), slots)
    return dict(counts=counts, age=age, unknown=np.array(unknown, dtype=str))


def main():
    check, ago = aggregate(np.array([128]), np.array([0, 1, 32, 33, 64, 65, 96, 97, 128, 129]), np.zeros(10, int))
    np.testing.assert_array_equal(check[0, :, 0], [2, 2, 2, 2])
    assert ago[0, 0] == 0 and (ago[0, 1:] == -1).all()
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    folder = OUT / "fireclock_cache"
    folder.mkdir(exist_ok=True)
    counts = np.zeros((len(d), 4, 10), np.int16)
    age = np.full((len(d), 10), -1, np.int16)
    unknown = set()
    done = set()
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        cache = folder / (name.replace("/", "_") + ".npz")
        if not cache.exists():
            np.savez(cache, **extract(path, d.iloc[ix], h[ix]))
        with np.load(cache) as data:
            counts[ix], age[ix] = data["counts"], data["age"]
            unknown.update(data["unknown"].tolist())
        done.add(name)
        print(len(done), names.nunique(), counts[ix].sum(), sorted(unknown), flush=True)
    assert done == set(names) and not unknown
    seen = counts.any(1)
    np.testing.assert_array_equal(seen, age >= 0)
    np.testing.assert_array_equal(counts[:, ::-1].astype(bool).argmax(1)[seen], age[seen] // 32)
    assert (counts >= 0).all() and age.min() == -1 and age.max() <= 127
    # Compare with an independently sampled clip proxy. Broad item classes
    # can conceal item swaps, so discrepancies are expected.
    ready = OUT / "readystate-local.npy"
    if ready.exists():
        kind, ammo, reload = np.load(ready).transpose(3, 0, 1, 2)
        loss = ammo[:, :-1] - ammo[:, 1:]
        held = (kind >= 4) & (reload == 0) & (ammo >= 0)
        valid = held[:, :-1] & held[:, 1:] & (kind[:, :-1] == kind[:, 1:]) & (loss > 0)
        print("matching clip drops", (loss[valid] == counts[valid]).sum(), "of", valid.sum())
    np.savez(OUT / "fireclock-local.npz", counts=counts, age=age)
    print("shots", counts.sum(), "max bin", counts.max(), "active slots", seen.sum(), "cut tick", (age == 0).sum())


if __name__ == "__main__":
    main()
