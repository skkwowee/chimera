"""Extract anonymous cross-team event links for historical replay windows only."""

import numpy as np
import pandas as pd
from eventclock15 import rounds
from objectives15 import OUT, DemoParser, sources


def extract(path, rows):
    replay = DemoParser(str(path))
    pairs = rounds(replay)
    starts = [s for s, _ in pairs]
    roster = replay.parse_ticks(["team_num", "health", "X", "Y", "Z"], ticks=starts)
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    hits = replay.parse_event("player_hurt")
    links = np.zeros((len(rows), 16, 10, 10), np.uint8)
    for k, ix in rows.groupby("round").indices.items():
        s, e = pairs[k - 1]
        first = roster.loc[s]
        order = [sorted(first.index[(first.team_num == side) & (first.health > 0)]) for side in (2, 3)]
        assert list(map(len, order)) == [5, 5]
        index = {int(v): j for j, v in enumerate(order[0] + order[1])}
        ev = hits[(hits.tick >= s) & (hits.tick < e) & (hits.dmg_health > 0)]
        now = rows.iloc[ix].seconds.to_numpy() * 64 + s
        for row in ev.itertuples():
            if pd.isna(row.attacker_steamid) or pd.isna(row.user_steamid):
                continue
            i = index.get(int(row.attacker_steamid))
            j = index.get(int(row.user_steamid))
            if i is None or j is None or i // 5 == j // 5:
                continue
            lag = now - row.tick
            use = (lag >= 0) & (lag < 512)
            links[ix[use], 15 - lag[use] // 32, i, j] = 1
    return links


def main():
    root = OUT.parent / "chimera12"
    d = pd.concat([pd.read_csv(root / s / "rows.csv") for s in (".", "extra")], ignore_index=True)
    h = np.concatenate([np.load(root / s / "history.npy", mmap_mode="r")[..., 5] for s in (".", "extra")])
    names = d.series.astype(str) + "/" + d.demo
    cache = OUT / "contact_local"
    cache.mkdir(exist_ok=True)
    feat = np.zeros((len(d), 16, 10, 10), np.uint8)
    done = set()
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        filename = cache / (name.replace("/", "_") + ".npy")
        a = np.load(filename) if filename.exists() else extract(path, d.iloc[ix])
        assert a.shape == (len(ix), 16, 10, 10)
        actual = a.any(2)
        change = np.diff(h[ix], axis=1) < 0
        print(len(done) + 1, actual.sum(), (actual & change).sum(), change.sum(), flush=True)
        assert actual.any() and (actual & change).sum() > 0.9 * actual.sum()
        if not filename.exists():
            np.save(filename, a)
        feat[ix] = a
        done.add(name)
    assert done == set(names)
    np.save(OUT / "contact_local.npy", feat)


if __name__ == "__main__":
    main()
