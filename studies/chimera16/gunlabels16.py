"""Future labels only. Reproduce pooled damage and separately time firearm hits."""

import numpy as np
import pandas as pd
from fireclock16 import GUNS, DemoParser, sources
from history16 import OUT, development


def extract(path, rows, rounds):
    demo = DemoParser(str(path))
    roster = demo.parse_ticks(["team_num", "health"], ticks=rounds[:, 0].tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    events = demo.parse_event("player_hurt")
    events = events[events.dmg_health > 0].sort_values("tick")
    labels = np.zeros((len(rows), 10, 10, 2), np.int16)
    for k, ix in rows.groupby("round").indices.items():
        start, stop = rounds[k - 1]
        first = roster.loc[start]
        ids = [sorted(first.index[(first.team_num == side) & (first.health > 0)]) for side in (2, 3)]
        assert list(map(len, ids)) == [5, 5]
        index = {int(v): j for j, v in enumerate(ids[0] + ids[1])}
        now = rows.iloc[ix].seconds.to_numpy() * 64 + start
        for ev in events[(events.tick > start) & (events.tick <= stop)].itertuples():
            if pd.isna(ev.attacker_steamid) or pd.isna(ev.user_steamid):
                continue
            a = index.get(int(ev.attacker_steamid))
            b = index.get(int(ev.user_steamid))
            if a is None or b is None or a // 5 == b // 5:
                continue
            slot = int(ev.weapon not in GUNS)
            tick = ev.tick - now
            keep = (tick > 0) & (tick <= 320) & (labels[ix, a, b, slot] == 0)
            labels[ix[keep], a, b, slot] = tick[keep]
    return labels


def main():
    d = development()[0]
    names = d.series.astype(str) + "/" + d.demo
    cache = OUT / "gunlabels_local"
    cache.mkdir(exist_ok=True)
    old = np.load(OUT / "outcomes-local.npz")["damage"]
    labels = np.zeros((*old.shape, 2), np.int16)
    done = set()
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        key = name.replace("/", "_")
        file = cache / (key + ".npy")
        if not file.exists():
            with np.load(OUT / "smokecenters_local" / (key + ".npz")) as saved:
                z = extract(path, d.iloc[ix], saved["rounds"])
            np.save(file, z)
        z = np.load(file)
        pooled = np.where(z > 0, z, 999).min(3)
        np.testing.assert_array_equal(np.where(pooled == 999, 0, pooled), old[ix])
        labels[ix] = z
        done.add(name)
        print(len(done), names.nunique(), (z > 0).sum((0, 1, 2)), flush=True)
    assert done == set(names)
    np.save(OUT / "gunlabels-local.npy", labels)


if __name__ == "__main__":
    main()
