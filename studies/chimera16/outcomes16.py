"""Build anonymous future labels only. Never use this cache as model input."""

import sys

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, windows

# isort: split
from eventclock15 import rounds
from objectives15 import DemoParser, sources
from value16 import future


def extract(path, rows):
    demo = DemoParser(str(path))
    pairs = rounds(demo)
    roster = demo.parse_ticks(["team_num", "health"], ticks=[s for s, _ in pairs])
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    death = demo.parse_event("player_death")
    hit = demo.parse_event("player_hurt")
    hit = hit[hit.dmg_health > 0]
    when = np.zeros((len(rows), 10), np.int16)
    who = np.full_like(when, -1)
    damage = np.zeros((len(rows), 10, 10), np.int16)
    for k, ix in rows.groupby("round").indices.items():
        s, e = pairs[k - 1]
        first = roster.loc[s]
        order = [sorted(first.index[(first.team_num == side) & (first.health > 0)]) for side in (2, 3)]
        assert list(map(len, order)) == [5, 5]
        index = {int(v): j for j, v in enumerate(order[0] + order[1])}
        now = rows.iloc[ix].seconds.to_numpy() * 64 + s
        for events, isdeath in [(death, True), (hit, False)]:
            for row in events[(events.tick > s) & (events.tick <= e)].sort_values("tick").itertuples():
                if pd.isna(row.user_steamid):
                    continue
                j = index.get(int(row.user_steamid))
                if j is None:
                    continue
                i = -1 if pd.isna(row.attacker_steamid) else index.get(int(row.attacker_steamid), -1)
                delay = row.tick - now
                ok = (delay > 0) & (delay <= 320)
                if isdeath:
                    assert not when[ix[ok], j].any()
                    when[ix[ok], j] = delay[ok]
                    who[ix[ok], j] = i
                elif i >= 0 and i // 5 != j // 5:
                    ok &= damage[ix, i, j] == 0
                    damage[ix[ok], i, j] = delay[ok]
    return dict(when=when, who=who, damage=damage)


def main():
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    cache = OUT / "outcome_labels_local"
    cache.mkdir(exist_ok=True)
    done = set()
    data = {}
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        file = cache / (name.replace("/", "_") + ".npz")
        if not file.exists():
            np.savez(file, **extract(path, d.iloc[ix]))
        with np.load(file) as saved:
            for key, a in saved.items():
                if key not in data:
                    data[key] = np.empty((len(d), *a.shape[1:]), a.dtype)
                data[key][ix] = a
        done.add(name)
        print(len(done), names.nunique(), len(ix), flush=True)
        if "--test" in sys.argv:
            return
    assert done == set(names)
    nxt = future(windows(d, h)[0])[5]
    ix = np.flatnonzero(nxt >= 0)
    live = h[:, -1, :, 5] > 0
    expected = live[ix] & ~live[nxt[ix]]
    observed = data["when"][ix] > 0
    links = np.load(DEST / "contact_local.npy", mmap_mode="r")
    hits = links[nxt[ix], -10:].any(1)
    print(
        "Death disagreement",
        np.count_nonzero(expected != observed),
        "of",
        expected.sum(),
        "damage disagreement",
        np.count_nonzero(hits != (data["damage"][ix] > 0)),
        "of",
        hits.sum(),
        "already dead",
        np.count_nonzero((data["when"] > 0) & ~live),
    )
    assert np.array_equal(hits, data["damage"][ix] > 0)
    assert np.array_equal(expected, observed)
    assert not ((data["when"] > 0) & ~live).any()
    np.savez(OUT / "outcomes-local.npz", **data)


if __name__ == "__main__":
    main()
