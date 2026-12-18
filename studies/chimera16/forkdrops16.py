"""Retrospective labels from demo drops and pickups. Never used as forecast features."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from objectives15 import DemoParser, sources


def extract(path, key, d):
    ticks = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    parser = DemoParser(str(path))
    names = ["bomb_dropped", "bomb_pickup", "bomb_planted", "player_death"]
    ev = dict(parser.parse_events(names))
    roster = parser.parse_ticks(["team_num", "health"], ticks=ticks[:, 0].tolist())
    roster = roster[(roster.team_num == 2) & (roster.health > 0)]

    def events(name, start, end):
        if name not in ev:
            return []
        frame = ev[name]
        return sorted(
            (int(e.tick), int(e.user_steamid))
            for e in frame.itertuples()
            if start <= e.tick < end and pd.notna(e.user_steamid)
        )

    rows = []
    for k in d["round"].unique():
        start, end = ticks[k - 1]
        team = sorted(roster.loc[roster.tick == start, "steamid"].tolist())
        assert len(team) == 5
        drops, pickups, plants, deaths = [events(name, start, end) for name in names]
        for t, a in drops:
            if a not in team:
                continue
            same = (t, a) in deaths
            stop = min([end] + [u for u, _ in plants + drops if u > t])
            candidates = [(u, b) for u, b in pickups if t < u < stop and b in team]
            u, b = candidates[0] if candidates else (-1, -1)
            rows.append(
                [
                    k,
                    t - start,
                    team.index(a),
                    int(same),
                    u - t if u > 0 else -1,
                    team.index(b) if b in team else -1,
                    int(any(u == t for u, _ in pickups)),
                    end - t,
                ]
            )
    return np.asarray(rows, dtype=int).reshape(-1, 8)


def main():
    d = load_forecasts()[0]
    ids = d.series.astype(str) + "/" + d.demo
    cache = OUT / "forkdrops_local"
    cache.mkdir(exist_ok=True)
    done = set()
    records = []
    for path, name in sources():
        if name not in set(ids):
            continue
        assert name not in done
        done.add(name)
        key = name.replace("/", "_")
        file = cache / (key + ".npy")
        if not file.exists():
            np.save(file, extract(path, key, d[ids == name]))
        records.append(np.load(file))
        print(len(done), flush=True)
    assert done == set(ids)
    a = np.vstack(records)
    rows = []
    for death in (0, 1):
        v = a[a[:, 3] == death]
        rows.append(
            dict(
                same_tick_death=death,
                drops=len(v),
                same_tick_pickup=v[:, 6].sum(),
                later_pickup=(v[:, 4] > 0).sum(),
                within_two=((v[:, 4] > 0) & (v[:, 4] <= 128)).sum(),
                within_five=((v[:, 4] > 0) & (v[:, 4] <= 320)).sum(),
                same_player=(v[:, 2] == v[:, 5]).sum(),
                end_within_two=(v[:, 7] <= 128).sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "forkdrops.csv", index=False)


if __name__ == "__main__":
    main()
