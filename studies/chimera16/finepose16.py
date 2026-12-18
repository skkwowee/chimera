"""Development-only 8 Hz pose archive for the two seconds ending at each cutoff."""

import numpy as np
import pandas as pd
from fireclock16 import OUT, DemoParser, development, sources


def extract(path, key, d, h):
    starts = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"][:, 0]
    ticks = starts[d["round"].to_numpy() - 1] + 64 * d.seconds.to_numpy(int)
    history = ticks[:, None] - 8 * np.arange(16, -1, -1)
    assert (history[:, 0] >= starts[d["round"].to_numpy() - 1]).all()
    fields = ["X", "Y", "Z", "yaw", "pitch", "health"]
    roster = DemoParser(str(path)).parse_ticks(
        ["team_num", *fields], ticks=np.unique(np.r_[starts, history.ravel()]).tolist()
    )
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    out = np.zeros((len(d), 17, 10, 6), dtype="f")
    for k, ix in d.groupby("round").indices.items():
        first = roster.loc[starts[k - 1]]
        ids = [i for team in (2, 3) for i in sorted(first.index[(first.team_num == team) & (first.health > 0)])]
        assert len(ids) == 10
        z = roster.reindex(pd.MultiIndex.from_product([history[ix].ravel(), ids]))
        out[ix] = z[fields].to_numpy().reshape(-1, 17, 10, 6)
    out[~np.isfinite(out).all(3)] = 0
    return out


def main():
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    dest = OUT / "finepose_local"
    dest.mkdir(exist_ok=True)
    data = np.zeros((len(d), 17, 10, 6), dtype="f")
    done = set()
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        key = name.replace("/", "_")
        file = dest / (key + ".npy")
        z = np.load(file) if file.exists() else extract(path, key, d.iloc[ix], h[ix])
        check = z[:, ::4]
        np.testing.assert_array_equal(check[..., 5], h[ix, -5:, :, 5])
        live = check[..., 5] > 0
        np.testing.assert_allclose(check[live][:, :3], h[ix, -5:, :, :3][live], atol=0.01)
        if not file.exists():
            np.save(file, z)
        data[ix] = z
        done.add(name)
        if len(done) % 10 == 1:
            print(len(done), names.nunique(), flush=True)
    assert done == set(names)
    np.save(OUT / "finepose-local.npy", data)


if __name__ == "__main__":
    main()
