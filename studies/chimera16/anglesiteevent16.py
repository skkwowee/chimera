"""Anglesite. Recover the C4 event history exactly at the reading.

Development demos only. Freeze slot order follows numeric account
order by team. Join current pose health independently, then keep only
slots and relative ticks locally. The roster, inventory, zone, reported
active item and last unresolved release at or before the clock are
inputs. All later reports, including plant actor, are separate labels.
The dropper's location is a proxy for a possible pickup point.
"""

import time

import numpy as np
import pandas as pd
from fireclock16 import DemoParser, sources
from history16 import OUT, development
from orpimentbank16 import read
from zones16 import ZONE

FILE = OUT / "anglesiteevent-roster-local.npz"
KINDS = ("bomb_pickup", "bomb_dropped", "bomb_planted", "player_death", "bomb_defused")
INF = 99999


def extract(path, z, frame, ix):
    parser = DemoParser(str(path))
    ev = dict(parser.parse_events([*KINDS, "player_spawn"], player=["team_num", "X", "Y", "Z", "yaw"]))
    read = z["tick"][ix]
    start = read - (z["time"][ix] * 64).astype(int)
    end = read + z["last"][ix]
    tab = parser.parse_ticks(
        ["team_num", "health", "inventory", "active_weapon_name", ZONE], ticks=np.unique(np.r_[start, read]).tolist()
    )
    tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert tab.index.is_unique
    spawn = ev["player_spawn"]
    spawn = spawn[(spawn.user_team_num == 2) & spawn.user_steamid.notna()].sort_values("tick")
    rosters = {}
    lower = {}
    for s in np.unique(start):
        t = tab.loc[s]
        roster = [sorted(t.index[(t.team_num == side) & (t.health > 0)]) for side in (2, 3)]
        assert list(map(len, roster)) == [5, 5]
        rosters[s] = roster[0] + roster[1]
        h = spawn[spawn.tick <= s].drop_duplicates("user_steamid", keep="last").tail(5)
        lower[s] = max(s - 32 * 64, end[end < s].max(initial=0) + 1, int(h.tick.min()) if len(h) == 5 else s)
    ids = np.array([rosters[s] for s in start], np.uint64)
    pose = tab.reindex(pd.MultiIndex.from_arrays([np.repeat(read, 10), ids.ravel()]))
    hp = pose.health.fillna(0).to_numpy().reshape(len(ix), 10)
    np.testing.assert_array_equal(hp, z["cur"][ix, :, 5])
    bag = pose.inventory.apply(lambda v: isinstance(v, list) and "C4 Explosive" in v)
    # Substring matching also tags High Explosive Grenade.
    active = pose.active_weapon_name.fillna("").str.lower().isin(["c4", "c4 explosive"])
    item = np.stack([bag, active, pose[ZONE].eq(True).fillna(False)], 1).reshape(len(ix), 10, 3).astype(bool)
    item &= (hp > 0)[:, :, None]
    assert (item[:, :, 0].sum(1) <= 1).all() and not item[:, 5:, 0].any()
    assert not item[:, 5:, 1].any()
    data = [[] for _ in KINDS]
    for i, key in enumerate(KINDS):
        if key not in ev:
            continue
        for e in ev[key].itertuples():
            if pd.isna(e.user_steamid):
                continue
            if i < 3 and e.user_team_num != 2:
                continue
            data[i].append((int(e.tick), int(e.user_steamid), float(e.user_X), float(e.user_Y), float(e.user_Z)))
        data[i].sort()
    prefix = np.zeros((len(ix), 7))
    future = np.full((len(ix), 11), INF, int)
    for j, (s, r, b) in enumerate(zip(start, read, end, strict=True)):
        slot = {int(v): k for k, v in enumerate(rosters[s])}
        pick, drop, plant, death, defuse = (
            [(a, slot[q], *p) for a, q, *p in group if lower[s] <= a <= b and q in slot] for group in data
        )
        earlier = [x for x in drop if x[0] <= r]
        if earlier and not item[j, :, 0].any():
            t, k, *xyz = earlier[-1]
            if sum(e[0] == t for e in earlier) == 1 and not any(t <= a <= r for a, *_ in pick):
                prefix[j] = [1, r - t, k, any(a == t and w == k for a, w, *_ in death), *xyz]

        # Everything below contributes labels only.
        def first(events, after=r, r=r, b=b):
            return next(((a - r, w) for a, w, *_ in events if after < a <= b), (INF, -1))

        at, who = first(plant)
        dt, src = first(drop)
        if dt >= at:
            dt, src = INF, -1
        when, dst = first(pick)
        if when >= at:
            when, dst = INF, -1
        back, helper = first(pick, r + dt)
        if back >= at:
            back, helper = INF, -1
        lethal = dt < INF and any(a == r + dt and w == src for a, w, *_ in death)
        future[j] = [at, who, dt, src, when, dst, back, helper, lethal, *first(defuse)]
    return item, prefix, future


def main():
    z = read()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    groups = frame.groupby(frame.series.astype(str) + "/" + frame.demo).indices
    jobs = {k: p for p, k in sources() if k in groups}
    assert len(jobs) == len(groups) == 83
    n = len(frame)
    item = np.zeros((n, 10, 3), bool)
    brief = np.zeros((n, 7))
    labels = np.zeros((n, 11), int)
    timer = time.monotonic()
    for j, (key, idx) in enumerate(groups.items(), 1):
        try:
            item[idx], brief[idx], labels[idx] = extract(jobs[key], z, frame, idx)
        except Exception:
            print("failed", key, flush=True)
            raise
        if j % 8 == 1:
            print(j, key, round(time.monotonic() - timer, 1), flush=True)
    assert np.isfinite(brief).all()
    np.testing.assert_array_equal(labels[:, 0], np.minimum(INF, z["plant"]).astype(int))
    held = item[:, :, 0]
    print(
        "held, live releases, changed, pickup, drop, recovery",
        held.sum(),
        brief[:, 0].sum(),
        (held != (z["kit"][:, :, 0] > 0)).any(1).sum(),
        (labels[:, 4] <= 1280).sum(),
        (labels[:, 2] <= 1280).sum(),
        (labels[:, 6] <= 1280).sum(),
        flush=True,
    )
    np.savez_compressed(FILE, r=z["r"], tick=z["tick"], item=item, release=brief, future=labels)


if __name__ == "__main__":
    main()
