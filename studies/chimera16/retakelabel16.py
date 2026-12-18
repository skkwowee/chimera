"""Future labels only. Sample CT positions up to five seconds or round end."""

import numpy as np
import pandas as pd
from defusestart16 import DEST, OUT, DemoParser, development, rounds, sources


def main():
    d, h, _, _ = development()
    post = h[:, -1, 0, 13] > 0
    bomb = np.load(DEST / "clock_local.npy")[:, 1:]
    names = d.series.astype(str) + "/" + d.demo
    result = np.full((len(d), 11, 5), np.nan, dtype="f")
    folder = OUT / "retakelabel_local"
    folder.mkdir(exist_ok=True)
    done = np.zeros(len(d), bool)
    for path, name in sources():
        ix = np.flatnonzero(post & (names == name))
        if not len(ix):
            continue
        file = folder / (name.replace("/", "_") + ".npy")
        if not file.exists():
            demo = DemoParser(str(path))
            pairs = rounds(demo)
            rows = d.iloc[ix]
            starts = np.array([s for s, _ in pairs])
            now = starts[rows["round"].to_numpy() - 1] + 64 * rows.seconds.to_numpy()
            ticks = now[:, None] + 32 * np.arange(11)
            raw = demo.parse_ticks(
                ["team_num", "health", "X", "Y", "Z"], ticks=np.unique(np.r_[starts, ticks.ravel()]).tolist()
            )
            raw = raw[raw.team_num == 3].set_index(["tick", "steamid"])
            for k, sub in rows.groupby("round").indices.items():
                s, end = pairs[k - 1]
                first = raw.loc[s]
                ids = sorted(first.index[first.health > 0])
                assert len(ids) == 5
                data = raw.reindex(pd.MultiIndex.from_product([ticks[sub].ravel(), ids]))
                xyz = data[["X", "Y", "Z"]].to_numpy().reshape(-1, 11, 5, 3)
                hp = data.health.to_numpy().reshape(-1, 11, 5)
                i = ix[sub]
                np.testing.assert_array_equal(hp[:, 0], h[i, -1, 5:, 5])
                distance = np.linalg.norm(xyz - bomb[i, None, None, :], axis=-1)
                result[i] = np.where((ticks[sub, :, None] <= end) & (hp > 0), distance, np.nan)
            np.save(file, result[ix])
        result[ix] = np.load(file)
        done[ix] = True
        print(done.sum(), post.sum(), flush=True)
    np.testing.assert_array_equal(done, post)
    live = post[:, None] & (h[:, -1, 5:, 5] > 0)
    np.testing.assert_array_equal(np.isfinite(result[:, 0]), live)
    np.testing.assert_allclose(
        result[:, 0][live], np.linalg.norm(h[:, -1, 5:, :3] - bomb[:, None], axis=-1)[live], atol=0.1
    )
    np.save(OUT / "retakelabel-local.npy", result)


if __name__ == "__main__":
    main()
