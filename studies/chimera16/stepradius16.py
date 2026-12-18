"""Rejoin recorded player_sound step radii by exact tick and emitter."""

import numpy as np
import pandas as pd
from fireclock16 import DemoParser, sources
from history16 import OUT, load_forecasts


def main():
    dev = load_forecasts()[0]
    names = set(dev.series.astype(str) + "/" + dev.demo)
    folder = OUT / "stepradius_local"
    folder.mkdir(exist_ok=True)
    rows = []
    for path, name in sources():
        if name not in names:
            continue
        key = name.replace("/", "_") + ".npz"
        data = np.load(OUT / "tapclock_v2_local" / key)
        file = folder / key
        if not file.exists():
            ticks = np.load(OUT / "smokecenters_local" / key)["rounds"]
            parser = DemoParser(str(path))
            raw = parser.parse_ticks(["team_num", "health"], ticks=ticks[:, 0].tolist())
            raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
            sound = parser.parse_event("player_sound")
            sound = sound[sound.step].drop_duplicates(["tick", "user_steamid"], keep="last")
            cache = {}
            for k, start, end in data["spans"]:
                first = raw.loc[ticks[k - 1, 0]]
                ids = [str(i) for t in (2, 3) for i in sorted(first.index[(first.team_num == t) & (first.health > 0)])]
                assert len(ids) == 10
                ev = sound[(sound.tick >= start) & (sound.tick <= end)]
                idx = pd.Index(ids).get_indexer(ev.user_steamid.astype(str))
                assert (idx >= 0).all()
                radius = np.full((end - start + 1, 10), -1, dtype="f")
                radius[ev.tick.to_numpy(dtype=int) - start, idx] = ev.radius
                np.testing.assert_array_equal(radius >= 0, data[f"e{k}"][:, :, 6])
                cache[str(k)] = radius
            np.savez_compressed(file, **cache)
        with np.load(file) as z:
            for v in z.values():
                rows.extend(v[v >= 0].tolist())
        names.remove(name)
        print(len(names), len(rows), flush=True)
    assert not names
    pd.Series(rows, name="radius").value_counts().rename("steps").to_csv(OUT / "stepradius.csv")


if __name__ == "__main__":
    main()
