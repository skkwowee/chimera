"""Extract anonymous times of roster exits through round end, including short final windows."""

import numpy as np
import pandas as pd
from eventclock15 import OUT, DemoParser, rounds, sources


def extract(path, rows):
    replay = DemoParser(str(path))
    pairs = rounds(replay)
    events = replay.parse_event("player_death")[["tick", "user_steamid"]]
    roster = replay.parse_ticks(["team_num", "health"], ticks=[a for a, _ in pairs])
    ticks = np.full((len(rows), 11), -1, np.int32)
    for k, ix in rows.groupby("round").indices.items():
        start, end = pairs[k - 1]
        first = roster[(roster.tick == start) & (roster.health > 0)]
        sides = [sorted(first.steamid[first.team_num == side].astype(int)) for side in (2, 3)]
        assert list(map(len, sides)) == [5, 5]
        order = sides[0] + sides[1]
        times = start + 64 * rows.seconds.to_numpy()[ix]
        ticks[ix, 10] = end - times
        for tick, user in events[(events.tick > start) & (events.tick <= end)].itertuples(index=False):
            if pd.isna(user) or int(user) not in order:
                continue
            slot = order.index(int(user))
            assert (ticks[ix, slot] == -1).all()
            ticks[ix, slot] = np.maximum(0, tick - times)
    return ticks


def main():
    root = OUT.parent / "chimera12"
    d = pd.concat([pd.read_csv(root / s / "rows.csv") for s in (".", "extra")], ignore_index=True)
    h = np.concatenate([np.load(root / s / "history.npy", mmap_mode="r")[:, -1, :, 5] for s in (".", "extra")])
    names = d.series.astype(str) + "/" + d.demo
    cache = OUT / "firsttick_local"
    cache.mkdir(exist_ok=True)
    table = np.full((len(d), 11), -1, np.int32)
    done = set()
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        file = cache / (name.replace("/", "_") + ".npy")
        z = np.load(file) if file.exists() else extract(path, d.iloc[ix])
        assert z.shape == (len(ix), 11)
        assert (z[:, 10] > 0).all() and (z[:, :10] <= z[:, 10:]).all()
        if not file.exists():
            np.save(file, z)
        table[ix] = z
        done.add(name)
        print(len(done), len(set(names)), int(((z[:, :10] == 0) != (h[ix] <= 0)).sum()), flush=True)
    assert done == set(names)
    np.testing.assert_array_equal(table[:, 10], pd.read_csv(root / "endpoint/labels.csv").remaining)
    print("status mismatches", ((table[:, :10] == 0) != (h <= 0)).sum())
    np.save(OUT / "firsttick_local.npy", table)


if __name__ == "__main__":
    main()
