"""Untied opposing firearm injuries throughout scored development rounds.
Cache local only. Keep round endings and repeated hits, and flag earlier
sample membership. Tick offsets start at the replay round anchor.
"""

import numpy as np
import pandas as pd
from fireclock16 import GUNS, DemoParser, sources
from history16 import OUT, load_forecasts


def extract(path, rows, name, sampled):
    demo = DemoParser(str(path))
    bounds = np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz"))["rounds"]
    events = dict(demo.parse_events(["weapon_fire", "player_hurt"]))
    fire = events["weapon_fire"]
    fire = fire[fire.weapon.str.removeprefix("weapon_").isin(GUNS)]
    hurt = events["player_hurt"]
    hurt = hurt[hurt.dmg_health > 0].sort_values("tick", kind="stable")
    fields = ["X", "Y", "Z", "yaw", "pitch", "health"]
    t = hurt.tick.to_numpy(int)
    roster = demo.parse_ticks(["team_num", *fields], ticks=np.unique(np.r_[bounds[:, 0], t - 1, t - 17]).tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    result = []
    for number, frame in rows.groupby("round"):
        start, end = bounds[number - 1]
        first = roster.loc[start]
        ids = [p for team in (2, 3) for p in sorted(first.index[(first.team_num == team) & (first.health > 0)])]
        assert len(ids) == 10
        players = pd.Index(list(map(str, ids)))
        g = hurt[(hurt.tick > start) & (hurt.tick <= end)]
        f = fire[(fire.tick > start) & (fire.tick <= end)]
        a = players.get_indexer(g.attacker_steamid.astype(str))
        b = players.get_indexer(g.user_steamid.astype(str))
        shot = players.get_indexer(f.user_steamid.astype(str))
        when = f.tick.to_numpy(int)
        hit = g.tick.to_numpy(int)
        valid = g.weapon.str.removeprefix("weapon_").isin(GUNS).to_numpy() & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        tied = g.duplicated(["tick", "user_steamid"], keep=False).to_numpy()
        selected = np.flatnonzero(valid & ~tied)
        if not len(selected):
            continue
        ticks = hit[selected, None] - [1, 17]
        poses = (
            roster.reindex(pd.MultiIndex.from_product([ticks.ravel(), ids]))[fields]
            .to_numpy(dtype="f")
            .reshape(-1, 2, 10, 6)
        )
        poses[~np.isfinite(poses).all(3)] = 0
        poses[ticks < start] = 0
        row = frame.index.min()
        for m, q in enumerate(selected):
            i, j = a[q], b[q]
            dt = hit - hit[q]
            lag = when - hit[q]
            reply = np.full(10, 33, int)
            incoming = reply.copy()
            fresh = np.ones(10, bool)
            for k in range(5 * (j // 5), 5 * (j // 5) + 5):
                back = valid & (a == k) & (b == i)
                other = valid & (a == k) & (b != i)
                inc = valid & (a == i) & (b == k)
                reply[k] = dt[back & (dt > 0)].min(initial=33)
                incoming[k] = dt[inc & (dt > 0)].min(initial=33)
                fresh[k] = not (
                    ((shot == k) & (lag >= -32) & (lag <= 0)).any()
                    or (((back | inc) | (other & (dt < 0))) & (dt >= -32) & (dt <= 0)).any()
                )
            offset = int(hit[q] - start)
            result.append(
                dict(
                    r=row,
                    i=i,
                    j=j,
                    tick=offset,
                    remaining=end - hit[q],
                    pose=poses[m],
                    reply=reply,
                    incoming=incoming,
                    fresh=fresh,
                    sampled=(row, offset, i, j) in sampled,
                )
            )
    return {key: np.asarray([z[key] for z in result]) for key in result[0]}


def main():
    d = load_forecasts()[0]
    ev = np.load(OUT / "retaliate-local.npz")["event"][: len(d)]
    r, j = np.where((ev[..., 0] > 0) & (ev[..., 5] == 0))
    row = d.groupby(["series", "demo", "round"]).seconds.transform(lambda x: x.index.min()).to_numpy()
    sampled = set(zip(row[r], d.seconds.to_numpy()[r] * 64 - ev[r, j, 0], ev[r, j, 1], j))
    assert len(sampled) == 1594
    names = d.series.astype(str) + "/" + d.demo
    paths = dict((name, path) for path, name in sources() if name in set(names))
    assert len(paths) == names.nunique() == 35
    root = OUT / "allhit_local"
    root.mkdir(exist_ok=True)
    items = []
    for name, rows in d.groupby(names, sort=False):
        dest = root / (name.replace("/", "_") + ".npz")
        if not dest.exists():
            np.savez(dest, **extract(paths[name], rows, name, sampled))
        items.append(dict(np.load(dest)))
        if len(items) % 5 == 0:
            print(len(items), flush=True)
    data = {key: np.concatenate([z[key] for z in items]) for key in items[0]}
    assert data["sampled"].sum() == 1594
    np.savez(OUT / "allhit-local.npz", **data)
    print(len(data["r"]), np.sum(data["remaining"] < 32), (data["pose"][:, :, :, 5].max(2) == 0).sum(0))


if __name__ == "__main__":
    main()
