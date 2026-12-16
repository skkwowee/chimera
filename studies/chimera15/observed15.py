"""Replay-reported player states synchronized to the existing anonymous histories."""

import numpy as np
import pandas as pd
from eventclock15 import rounds
from objectives15 import OUT, DemoParser, sources

FIELDS = ["spotted", "flash_duration", "is_scoped", "is_defusing"]


def extract(path, rows, step=32, frames=17, extra=()):
    replay = DemoParser(str(path))
    pairs = rounds(replay)
    times = np.array([pairs[k - 1][0] for k in rows["round"]]) + 64 * rows.seconds.to_numpy()
    ticks = times[:, None] - np.arange(frames - 1, -1, -1) * step
    used = np.unique(np.r_[ticks.ravel(), [a for a, _ in pairs]])
    cols = ["X", "Y", "Z", "health"]
    raw = replay.parse_ticks(cols + ["team_num"] + FIELDS + list(extra), ticks=used.tolist())
    raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert raw.index.is_unique
    results = np.full((len(rows), frames, 10, 8 + len(extra)), np.nan, np.float32)
    for k, ix in rows.groupby("round").indices.items():
        first = raw.loc[pairs[k - 1][0]]
        roster = [sorted(first.index[(first.team_num == side) & (first.health > 0)]) for side in [2, 3]]
        assert list(map(len, roster)) == [5, 5]
        ids = roster[0] + roster[1]
        grid = pd.MultiIndex.from_product([ticks[ix].ravel(), ids])
        results[ix] = (
            raw.reindex(grid)[cols + FIELDS + list(extra)]
            .to_numpy(dtype=np.float32)
            .reshape(-1, frames, 10, 8 + len(extra))
        )
    return results


def main():
    root = OUT.parent / "chimera12"
    d = pd.concat([pd.read_csv(root / s / "rows.csv") for s in (".", "extra")], ignore_index=True)
    h = np.concatenate([np.load(root / s / "history.npy", mmap_mode="r")[..., [0, 1, 2, 5]] for s in (".", "extra")])
    names = d.series.astype(str) + "/" + d.demo
    cache = OUT / "observed_local"
    cache.mkdir(exist_ok=True)
    feat = np.full_like(h, np.nan)
    done = set()
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        filename = cache / (name.replace("/", "_") + ".npy")
        a = np.load(filename) if filename.exists() else extract(path, d.iloc[ix])
        np.testing.assert_array_equal(a[..., :4], h[ix])
        assert np.isfinite(a).all()
        if not filename.exists():
            np.save(filename, a)
        feat[ix] = a[..., 4:] * (h[ix, ..., 3:4] > 0)
        done.add(name)
        print(len(done), len(ix), (feat[ix] > 0).sum((0, 1, 2)).tolist(), flush=True)
    assert done == set(names) and np.isfinite(feat).all()
    np.save(OUT / "observed_local.npy", feat)


if __name__ == "__main__":
    main()
