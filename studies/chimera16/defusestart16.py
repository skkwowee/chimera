"""Future labels only. First sampled defusing flag per CT in the next five seconds."""

import sys

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development

# isort: split
from eventclock15 import rounds
from objectives15 import DemoParser, sources


def extract(path, rows, h, observed, step=8):
    demo = DemoParser(str(path))
    pairs = rounds(demo)
    starts = np.array([s for s, _ in pairs])
    now = starts[rows["round"].to_numpy() - 1] + 64 * rows.seconds.to_numpy()
    times = now[:, None] + np.arange(0, 321, step)
    raw = demo.parse_ticks(
        ["team_num", "health", "is_defusing"], ticks=np.unique(np.r_[starts, times.ravel()]).tolist()
    )
    out = np.zeros((len(rows), 320 // step, 5), bool)
    raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    for k, ix in rows.groupby("round").indices.items():
        s, end = pairs[k - 1]
        first = raw.loc[s]
        ct = sorted(first.index[(first.team_num == 3) & (first.health > 0)])
        assert len(ct) == 5
        grid = pd.MultiIndex.from_product([now[ix], ct])
        np.testing.assert_array_equal(raw.health.reindex(grid).to_numpy().reshape(-1, 5), h[ix, -1, 5:, 5])
        flags = raw.reindex(pd.MultiIndex.from_product([times[ix].ravel(), ct]))
        seen = (flags.is_defusing.eq(True) & (flags.health > 0)).to_numpy().reshape(-1, times.shape[1], 5)
        np.testing.assert_array_equal(seen[:, 0], observed[ix])
        seen = seen & (times[ix, :, None] <= end)
        out[ix] = seen[:, 1:]
    assert not out.any(1)[h[:, -1, 5:, 5] <= 0].any()
    if step == 8:
        return np.where(out.any(1), (out.argmax(1) + 1) * 8, 0)
    return out


def main():
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    result = np.zeros((len(d), 5), np.int16)
    observed = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -1, 5:, 3] > 0
    done = set()
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        result[ix] = extract(path, d.iloc[ix], h[ix], observed[ix])
        done.add(name)
        print(len(done), names.nunique(), (result[ix] > 0).sum(), flush=True)
        if "--test" in sys.argv and len(done) >= 3:
            return
    assert done == set(names)
    np.save(OUT / "defusestart-local.npy", result)


if __name__ == "__main__":
    main()
