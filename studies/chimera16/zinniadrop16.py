"""Zinnia. Recover C4 release evidence from development demos.

Use the latest T drop through the injury tick, after the first of the
last five T spawns by freeze time. Fall back to freeze if incomplete. Reject same-tick ambiguity and any
later pickup through the injury. Require empty live inventory. Origin
is the dropping player's pose. It does not give the object's location.
Store subsequent recovery as a separate scoring label. No player IDs.
"""

import numpy as np
from willowfinvalue16 import CACHE, FILE, OUT, DemoParser, development, sources

DROP = OUT / "zinniadrop-local.npz"


def main():
    d = development()[0]
    with np.load(FILE) as f:
        tick, r, e = f["clock"], f["r"], f["e"]
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(tick, f["tick"])
        held = f["fields"][:, :, 0].any(1)
    with np.load(OUT / "refugegrid-local.npz") as f:
        start = f["start"][e]
        end = tick + f["remaining"][e]
    frame = d.iloc[r].reset_index(drop=True)
    paths = {key: path for path, key in sources()}
    record = np.zeros((len(r), 8))
    wait = np.full(len(r), 99999)
    for n, ((s, m), ids) in enumerate(frame.groupby(["series", "demo"]).indices.items()):
        parser = DemoParser(str(paths[f"{s}/{m}"]))
        ev = dict(
            parser.parse_events(
                ["bomb_pickup", "bomb_dropped", "player_spawn", "player_death"],
                player=["team_num", "X", "Y", "Z", "yaw"],
            )
        )
        drops = ev["bomb_dropped"].sort_values("tick")
        drops = drops[drops.user_team_num == 2]
        pickups = ev["bomb_pickup"].tick.to_numpy()
        spawn = ev["player_spawn"]
        spawn = spawn[(spawn.user_team_num == 2) & spawn.user_steamid.notna()].sort_values("tick")
        deaths = ev["player_death"]
        for first in np.unique(start[ids]):
            actors = spawn[spawn.tick <= first].drop_duplicates("user_steamid", keep="last").tail(5)
            lower = actors.tick.min() if len(actors) == 5 else first
            earlier = end[ids][end[ids] < first]
            lower = max(lower, earlier.max(initial=-1) + 1, first - 64 * 32)
            for i in ids[start[ids] == first]:
                now = tick[i]
                tmp = drops[(drops.tick >= lower) & (drops.tick <= now)]
                if tmp.empty:
                    continue
                a = tmp.iloc[-1]
                t = int(a.tick)
                if (tmp.tick == t).sum() > 1 or ((pickups >= t) & (pickups <= now)).any():
                    continue
                death = ((deaths.tick == t) & (deaths.user_steamid == a.user_steamid)).any()
                record[i] = [1, (now - t) / 64, death, t < first, a.user_X, a.user_Y, a.user_Z, a.user_yaw]
                future = pickups[(pickups > now) & (pickups < end[i])]
                if len(future):
                    wait[i] = future.min() - now
        if n % 10 == 0:
            print(n, int(record[:, 0].sum()), flush=True)
    assert n == 82
    found = record[:, 0] > 0
    print("reports, conflict, missing", found.sum(), (found & held).sum(), (~found & ~held).sum())
    record[held] = 0
    assert np.isfinite(record).all()
    print(
        "eligible, released on death, prefreeze, collected in 5s",
        record[:, :1].sum(),
        record[:, 2:4].sum(0),
        ((record[:, 0] > 0) & (wait <= 320)).sum(),
    )
    fields = dict(e=e, r=r, record=record, wait=wait)
    if DROP.exists():
        with np.load(DROP) as f:
            for k, a in fields.items():
                np.testing.assert_array_equal(f[k], a)
    else:
        np.savez(DROP, **fields)


if __name__ == "__main__":
    main()
