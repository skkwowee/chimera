"""Extract development poses at the reference tick and +8/+16/+32 in RAM."""

from pathlib import Path

import numpy as np
import pandas as pd
from estuaryrole16 import core
from gaplivecache16 import FIELDS, DemoParser, sources
from history16 import OUT, development

ROOT = Path("/dev/shm/chimera16-worldticks")
OFF = np.array([0, 8, 16, 32])


def extract():
    d = development()[0]
    t = core()
    r = t["r"]
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    files = {name: p for p, name in sources()}
    ROOT.mkdir(exist_ok=True)
    for j, name in enumerate(sorted(set(names))):
        key = name.replace("/", "_")
        dest = ROOT / (key + ".npz")
        ids = np.flatnonzero(names == name)
        times = t["tick"][ids, None] + OFF
        if dest.exists():
            with np.load(dest) as f:
                np.testing.assert_array_equal(f["r"], r[ids])
                np.testing.assert_array_equal(f["times"], times)
            continue
        row = d.iloc[r[ids]]
        with np.load(OUT / "smokecenters_local" / (key + ".npz")) as f:
            start, end = f["rounds"][row["round"].to_numpy() - 1].T
        req = np.unique(np.r_[start, times[times <= end[:, None]]])
        data = DemoParser(str(files[name])).parse_ticks(["team_num", *FIELDS], ticks=req.tolist())
        data = data[data.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        x = np.zeros((len(ids), len(OFF), 10, len(FIELDS)), dtype="f")
        for group in row.groupby("round").indices.values():
            init = data.loc[start[group[0]]]
            roster = [v for team in [2, 3] for v in sorted(init.index[(init.team_num == team) & (init.health > 0)])]
            assert len(roster) == 10
            idx = pd.MultiIndex.from_product([times[group].ravel(), roster])
            x[group] = data.reindex(idx)[FIELDS].fillna(0).to_numpy(dtype="f").reshape(len(group), len(OFF), 10, -1)
        x[times > end[:, None]] = 0
        np.testing.assert_allclose(x[:, 0, :, :6], t["x"][ids, -1, :, :6], atol=1e-4)
        tmp = dest.with_suffix(".new.npz")
        np.savez_compressed(tmp, r=r[ids], times=times, x=x)
        tmp.replace(dest)
        if j % 10 == 0:
            print(j, flush=True)
    print("demos", len(set(names)))


if __name__ == "__main__":
    extract()
