"""Retrospective full-tick audit. Local cache only, never join to forecast inputs."""

import numpy as np
import pandas as pd
from fireclock16 import GUNS, DemoParser, sources
from history16 import DEST, OUT, load_forecasts


def parse(path, key, rows, file):
    ticks = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    plant = np.load(DEST / "clock_local" / (key + ".npy"))
    spans = []
    for k in rows["round"].unique():
        s, end = ticks[k - 1]
        if np.isfinite(plant[k - 1, 0]) and s + plant[k - 1, 0] < end:
            assert s <= s + plant[k - 1, 0] < end
            spans.append((k, int(s + plant[k - 1, 0]), int(end)))
    if not spans:
        np.savez(file, spans=np.empty((0, 3), int))
        return
    parser = DemoParser(str(path))
    names = ["bomb_begindefuse", "bomb_abortdefuse", "bomb_defused", "player_sound", "weapon_fire", "weapon_reload"]
    events = dict(parser.parse_events(names))
    sample = np.concatenate([np.arange(t, end + 1) for _, t, end in spans])
    raw = parser.parse_ticks(
        ["team_num", "health", "is_defusing", "X", "Y", "Z", "yaw", "pitch", "duck_amount"],
        ticks=np.r_[sample, ticks[:, 0]].tolist(),
    )
    raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    cache = dict(spans=np.array(spans), totals=np.array([len(events.get(name, [])) for name in names]))
    for k, start, end in spans:
        first = raw.loc[ticks[k - 1, 0]]
        groups = [sorted(first.index[(first.team_num == side) & (first.health > 0)]) for side in (2, 3)]
        assert list(map(len, groups)) == [5, 5]
        ids = groups[0] + groups[1]
        sub = raw.reindex(pd.MultiIndex.from_product([np.arange(start, end + 1), ids]))
        a = (
            sub[["health", "is_defusing", "X", "Y", "Z", "yaw", "pitch", "duck_amount"]]
            .fillna(0)
            .to_numpy(dtype="f")
            .reshape(-1, 10, 8)
        )
        cache[f"x{k}"] = a
        cache[f"bomb{k}"] = plant[k - 1, 1:]
        signals = np.zeros((len(a), 10, 7), dtype=bool)
        for j, name in enumerate(names):
            if name not in events:
                continue
            z = events[name]
            z = z[(z.tick >= start) & (z.tick <= end)]
            if name == "weapon_fire":
                z = z[z.weapon.str.removeprefix("weapon_").isin(GUNS)]
            if z.empty:
                continue
            slots = pd.Index(list(map(str, ids))).get_indexer(z.user_steamid.astype(str))
            assert (slots >= 0).all()
            channel = np.where(z.step, 6, j) if name == "player_sound" else j
            signals[z.tick.to_numpy(dtype=int) - start, slots, channel] = True
        cache[f"e{k}"] = signals
    np.savez_compressed(file, **cache)


def main():
    dev = load_forecasts()[0]
    folder = OUT / "tapclock_v2_local"
    folder.mkdir(exist_ok=True)
    names = dev.series.astype(str) + "/" + dev.demo
    done = set()
    for path, name in sources():
        rows = dev[names == name]
        if rows.empty:
            continue
        key = name.replace("/", "_")
        file = folder / (key + ".npz")
        if not file.exists():
            parse(path, key, rows, file)
        done.add(name)
        print(len(done), names.nunique(), flush=True)
    assert done == set(names)


if __name__ == "__main__":
    main()
